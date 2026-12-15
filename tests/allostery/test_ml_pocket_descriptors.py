"""Unit and integration tests for allostery.ml.pocket_descriptors and allostery._learned_shared."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from allostery._learned_shared import (
    TIER1_LEAKAGE_CLEAN_TARGETS,
    TIER1_STRICT_L0_CLEAN_TARGETS,
    get_leakage_clean_targets,
    get_strict_l0_clean_targets,
    load_ml_manifest,
    measure_raw_vs_canonical_se3_drift,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    run_in_tempdir,
    write_cleaned_pdb,
)
from allostery.ml import TRADITIONAL_ML_SOLVER_REGISTRY, TRADITIONAL_ML_SOLVERS
from allostery.ml.pocket_descriptors import (
    FPocketDrugScoreSolver,
    FPocketPocketScoreSolver,
    P2RankSolver,
    parse_fpocket_drug_scores,
    parse_fpocket_pocket_scores,
    parse_p2rank_residues_csv,
)
from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.models import ResidueInfo, ResolutionTier

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_structure(
    n_residues: int = 10,
    *,
    tier: ResolutionTier = ResolutionTier.R1,
    chain_id: str = "A",
) -> tuple[CleanedStructure, GraphBundle]:
    """Build a deterministic synthetic helical protein structure + GraphBundle."""
    residues: list[ResidueInfo] = []
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    ca_list: list[np.ndarray] = []
    cb_list: list[np.ndarray] = []

    comps = ["ALA", "LEU", "VAL", "PHE", "GLU", "LYS", "ASP", "ARG", "SER", "THR"]
    for i in range(n_residues):
        theta = i * 1.75
        ca = np.array([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * i], dtype=np.float64)
        cb = ca + np.array([1.2 * np.cos(theta), 1.2 * np.sin(theta), 0.2], dtype=np.float64)
        n_atom = ca + np.array([-0.7, 0.4, -0.5], dtype=np.float64)
        c_atom = ca + np.array([0.7, -0.4, 0.5], dtype=np.float64)
        o_atom = c_atom + np.array([0.0, 0.9, 0.3], dtype=np.float64)
        comp = comps[i % len(comps)]
        key = f"{chain_id}:{i + 10}"
        residues.append(
            ResidueInfo(
                key=key,
                chain=chain_id,
                auth_seq_id=i + 10,
                ins_code="",
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(cb[0]), float(cb[1]), float(cb[2])),
                rsasa=0.4,
                ca_neighbors_10a=4,
            )
        )
        ca_list.append(ca)
        cb_list.append(cb)
        if tier == ResolutionTier.R3:
            heavy_atoms_by_idx.append([("CA", "C", ca)])
        else:
            heavy_atoms_by_idx.append(
                [
                    ("N", "N", n_atom),
                    ("CA", "C", ca),
                    ("C", "C", c_atom),
                    ("O", "O", o_atom),
                    ("CB", "C", cb),
                ]
            )

    ca_coords = np.vstack(ca_list)
    cb_coords = np.vstack(cb_list)
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_dmat = np.sqrt(np.sum(diff * diff, axis=-1))

    struct = CleanedStructure(
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=[chain_id],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8 if tier != ResolutionTier.R3 else 5.0,
        title="Synthetic test helix",
        resolution_tier=tier,
        b_factor_valid=tier != ResolutionTier.R3,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=np.full(n_residues, 0.4, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n_residues, 4, dtype=np.int64),
        z_b_array=np.zeros(n_residues, dtype=np.float64),
        ca_dmat=ca_dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )
    graph = build_structural_graph(struct)
    return struct, graph


# ---------------------------------------------------------------------------
# Offline unit tests: _learned_shared.py utilities
# ---------------------------------------------------------------------------


def test_learned_shared_manifest_fallback_and_env(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent_manifest.json"
    assert load_ml_manifest(missing) == {}

    sample_manifest = tmp_path / "manifest.json"
    sample_manifest.write_text(json.dumps({"models": {"p2rank": {"status": "READY"}}}), encoding="utf-8")
    loaded = load_ml_manifest(sample_manifest)
    assert loaded["models"]["p2rank"]["status"] == "READY"

    env = ml_cache_env({"CUSTOM_FLAG": "1"})
    assert env["HF_HOME"].endswith(".tools/models/hf_cache")
    assert env["TORCH_HOME"].endswith(".tools/models/torch_cache")
    assert env["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["CUSTOM_FLAG"] == "1"

    assert ml_env_python("ml_torch").as_posix().endswith(".tools/envs/ml_torch/bin/python")
    assert ml_tool_path("p2rank/p2rank_2.5.1/prank").as_posix().endswith(
        ".tools/p2rank/p2rank_2.5.1/prank"
    )


def test_parse_fpocket_pocket_scores_negative_pls_sentinel(tmp_path: Path) -> None:
    """Regression test: negative HEADER 0 PLS pockets must NOT clip into 0.0 background."""
    rmap = [
        {"pdb_chain": "A", "resseq": 10 + i, "icode": "", "idx": i}
        for i in range(6)
    ]
    out_dir = tmp_path / "neg_out"
    pdir = out_dir / "pockets"
    pdir.mkdir(parents=True)

    # Pocket 1: positive (+0.42) on res 10
    (pdir / "pocket1_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : 0.420\n"
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    # Pocket 2: negative (-0.25) on res 11 & 12
    (pdir / "pocket2_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : -0.250\n"
        "ATOM      1  CA  LEU A  11       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  VAL A  12       2.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    # Pocket 3: more negative (-0.989) on res 12 (overlaps Pocket 2) & res 13
    (pdir / "pocket3_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : -0.989\n"
        "ATOM      1  CA  VAL A  12       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  PHE A  13       3.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )

    scores, n_pockets = parse_fpocket_pocket_scores(out_dir, rmap, 6)
    assert n_pockets == 3
    expected_bg = -0.989 - 1.0
    assert scores[0] == pytest.approx(0.42)
    assert scores[1] == pytest.approx(-0.25)
    assert scores[2] == pytest.approx(-0.25)  # max(-0.25, -0.989)
    assert scores[3] == pytest.approx(-0.989)
    assert scores[4] == pytest.approx(expected_bg)
    assert scores[5] == pytest.approx(expected_bg)
    # Strict monotone ordering: positive > less-neg > more-neg > non-pocket background
    assert scores[0] > scores[1] > scores[3] > scores[4]

    # All-positive pockets keep 0.0 non-pocket background
    pos_dir = tmp_path / "pos_out"
    (pos_dir / "pockets").mkdir(parents=True)
    (pos_dir / "pockets" / "pocket1_atm.pdb").write_text(
        "HEADER 0 - Pocket Score : 0.750\n"
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    pos_scores, n_pos = parse_fpocket_pocket_scores(pos_dir, rmap, 6)
    assert n_pos == 1
    assert pos_scores[0] == pytest.approx(0.75)
    assert pos_scores[1] == pytest.approx(0.0)


def test_learned_shared_leakage_table_integrity() -> None:
    expected_keys = {
        "fpocket",
        "fpocket_drug_score",
        "p2rank",
        "allopred",
        "pocketminer",
        "pesto",
        "grasp",
        "vnegnn",
        "vn_egnn",
        "kalasanty",
        "puresnet_v1",
        "deeppocket",
        "unisite_3d",
        "unisite_1d",
        "bindembed21",
        "deepallo",
        "cryptobench",
        "seq2pocket",
        "seq2pocket_cbs",
        "ifsite",
        "mef_allosite",
        "af2bind",
    }
    assert set(TIER1_LEAKAGE_CLEAN_TARGETS) == expected_keys
    assert set(TIER1_STRICT_L0_CLEAN_TARGETS) == expected_keys
    # Every listed target ID must belong to locked v1.2 tier1_dev.json (n=25), sorted & unique
    tier1_manifest = json.loads(
        (REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8")
    )
    assert tier1_manifest["version"] == "1.2"
    valid_v12_ids = {entry["target_id"] for entry in tier1_manifest["entries"]}
    assert len(valid_v12_ids) == 25
    # Temporal post-2010 proxy for UNDISCLOSED_SPLIT fpocket solvers (H-08)
    assert len(get_leakage_clean_targets("fpocket") or []) == 11
    assert len(get_leakage_clean_targets("fpocket_drug_score") or []) == 11
    # v1.2 L2/L3-clean counts
    assert len(get_leakage_clean_targets("unisite_3d") or []) == 8
    assert len(get_leakage_clean_targets("unisite_1d") or []) == 8
    assert len(get_leakage_clean_targets("seq2pocket_cbs") or []) == 16
    assert len(get_leakage_clean_targets("deeppocket") or []) == 15
    assert len(get_leakage_clean_targets("mef_allosite") or []) == 21
    assert len(get_leakage_clean_targets("af2bind") or []) == 22
    assert len(get_leakage_clean_targets("pocketminer") or []) == 22
    assert len(get_leakage_clean_targets("pesto") or []) == 3
    assert len(get_leakage_clean_targets("deepallo") or []) == 10
    assert len(get_leakage_clean_targets("ifsite") or []) == 14
    assert len(get_leakage_clean_targets("bindembed21") or []) == 25
    # Strict-L0 must always be a valid, sorted, duplicate-free subset of L2/L3-clean and v1.2 tier1_dev
    for key in expected_keys:
        l23_list = get_leakage_clean_targets(key) or []
        l0_list = get_strict_l0_clean_targets(key) or []
        assert l23_list == sorted(set(l23_list)), f"{key}: L2/L3 list not sorted/unique"
        assert l0_list == sorted(set(l0_list)), f"{key}: Strict-L0 list not sorted/unique"
        l23 = set(l23_list)
        l0 = set(l0_list)
        assert l23 <= valid_v12_ids, f"{key}: stale non-v1.2 IDs in L2/L3: {sorted(l23 - valid_v12_ids)}"
        assert l0 <= l23, f"{key}: Strict-L0 not subset of L2/L3-clean"
    p2rank_clean = get_leakage_clean_targets("p2rank")
    assert p2rank_clean is not None
    orig_len = len(p2rank_clean)
    assert orig_len == 23
    allopred_clean = get_leakage_clean_targets("allopred")
    assert allopred_clean is not None
    assert len(allopred_clean) == 23
    # Mutating returned copy must not mutate module-level constant
    p2rank_clean.append("MUTATED")
    assert len(TIER1_LEAKAGE_CLEAN_TARGETS["p2rank"] or []) == orig_len


def test_learned_shared_run_in_tempdir_and_se3_drift_helper() -> None:
    proc = run_in_tempdir(["python3", "-c", "import os; print(os.getcwd())"], prefix="ml_test_")
    assert proc.returncode == 0
    assert "ml_test_" in proc.stdout

    struct, _ = _make_synthetic_structure(n_residues=8)

    def _coord_sensitive(s: CleanedStructure) -> np.ndarray:
        return np.asarray([float(r.ca_xyz[0]) for r in s.residues], dtype=np.float64)

    def _invariant(s: CleanedStructure) -> np.ndarray:
        return np.asarray([float(r.auth_seq_id) / 100.0 for r in s.residues], dtype=np.float64)

    res = measure_raw_vs_canonical_se3_drift(_coord_sensitive, _invariant, struct, seed=42)
    assert res["raw_native_se3_drift"] > 1e-3
    assert res["raw_passed"] is False
    assert res["canonicalized_se3_drift"] <= 1e-12
    assert res["canonical_passed"] is True


# ---------------------------------------------------------------------------
# Offline unit tests: Registry, SolverMetadata contracts, and R3 rejection
# ---------------------------------------------------------------------------


def test_traditional_ml_registry_and_metadata_contracts() -> None:
    assert tuple(TRADITIONAL_ML_SOLVER_REGISTRY) == TRADITIONAL_ML_SOLVERS
    assert len(TRADITIONAL_ML_SOLVER_REGISTRY) == 3

    fp_pls = FPocketPocketScoreSolver()
    fp = FPocketDrugScoreSolver()
    pr = P2RankSolver()

    for solver in (fp_pls, fp, pr):
        assert isinstance(solver, AllostericSolver)
        assert solver.metadata.paradigm == "ml_dl"
        assert solver.metadata.taxonomy_group == "traditional_ml"
        assert solver.metadata.family == "pocket_descriptors"
        assert solver.metadata.track == "B"
        assert solver.metadata.uses_external_ml is True
        assert solver.metadata.uses_orthosteric_seed is False
        assert solver.metadata.r3_policy == "unsupported"
        assert solver.metadata.hyperparameters["canonicalized_for_se3"] is True

    assert fp_pls.metadata.solver_name == "fpocket"
    assert fp_pls.metadata.training_source == "LeGuilloux2009_PLS_LigandPockets"
    assert fp_pls.metadata.leakage_clean_targets is not None
    assert len(fp_pls.metadata.leakage_clean_targets) == 11
    assert "post-2010" in fp_pls.metadata.hyperparameters["leakage_audit_note"]

    assert fp.metadata.solver_name == "fpocket_drug_score"
    assert fp.metadata.training_source == "Crystal_Holo_DCD_NRDD_GLM"
    assert fp.metadata.leakage_clean_targets is not None
    assert len(fp.metadata.leakage_clean_targets) == 11
    assert "post-2010" in fp.metadata.hyperparameters["leakage_audit_note"]

    assert pr.metadata.solver_name == "p2rank"
    assert pr.metadata.training_source == "Crystal_Holo_CHEN11"
    assert pr.metadata.leakage_clean_targets is not None


def test_traditional_ml_solvers_reject_r3() -> None:
    r3_struct, r3_graph = _make_synthetic_structure(n_residues=8, tier=ResolutionTier.R3)
    for solver in (FPocketPocketScoreSolver(), FPocketDrugScoreSolver(), P2RankSolver()):
        with pytest.raises(RuntimeError, match="Tier R3"):
            solver.solve(r3_struct, r3_graph, ["A:10"])


# ---------------------------------------------------------------------------
# Offline unit tests: parsers
# ---------------------------------------------------------------------------


def test_parse_fpocket_scores_distinguishes_header_0_and_header_1(tmp_path: Path) -> None:
    struct, _ = _make_synthetic_structure(n_residues=6, chain_id="A")
    pdb_path = tmp_path / "syn1.pdb"
    residue_map = write_cleaned_pdb(struct, pdb_path)

    out_dir = tmp_path / "syn1_out"
    pockets_dir = out_dir / "pockets"
    pockets_dir.mkdir(parents=True)

    # Pocket 1: Pocket Score = 0.9900 (HEADER 0), Drug Score = 0.2500 (HEADER 1) -> res 10, 11
    (pockets_dir / "pocket1_atm.pdb").write_text(
        "\n".join(
            [
                "HEADER 0  - Pocket Score                      : 0.9900",
                "HEADER 1  - Drug Score                        : 0.2500",
                "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C",
                "ATOM      2  CA  LEU A  11       0.000   0.000   1.500  1.00  0.00           C",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Pocket 2: Pocket Score = 0.1000 (HEADER 0), Drug Score = 0.7200 (HEADER 1) -> res 11, 12
    (pockets_dir / "pocket2_atm.pdb").write_text(
        "\n".join(
            [
                "HEADER 0  - Pocket Score                      : 0.1000",
                "HEADER 1  - Drug Score                        : 0.7200",
                "ATOM      3  CA  LEU A  11       0.000   0.000   1.500  1.00  0.00           C",
                "ATOM      4  CA  VAL A  12       0.000   0.000   3.000  1.00  0.00           C",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    pocket_scores, n_pockets_pls = parse_fpocket_pocket_scores(out_dir, residue_map, len(struct.residues))
    assert n_pockets_pls == 2
    assert pocket_scores[0] == pytest.approx(0.99)
    assert pocket_scores[1] == pytest.approx(0.99)
    assert pocket_scores[2] == pytest.approx(0.10)

    drug_scores, n_pockets = parse_fpocket_drug_scores(out_dir, residue_map, len(struct.residues))
    assert n_pockets == 2
    assert drug_scores[0] == pytest.approx(0.25)
    # Residue index 1 (resseq 11) overlaps pocket 1 (0.25) and pocket 2 (0.72) -> max = 0.72
    assert drug_scores[1] == pytest.approx(0.72)
    assert drug_scores[2] == pytest.approx(0.72)
    assert drug_scores[3] == pytest.approx(0.0)


def test_parse_p2rank_residues_csv(tmp_path: Path) -> None:
    struct, _ = _make_synthetic_structure(n_residues=5, chain_id="A")
    pdb_path = tmp_path / "syn1.pdb"
    residue_map = write_cleaned_pdb(struct, pdb_path)

    csv_path = tmp_path / "syn1.pdb_residues.csv"
    csv_path.write_text(
        "\n".join(
            [
                "  chain, residue_label, residue_name, score, zscore, probability, pocket",
                "  A,   10, ALA,  0.3113,  -0.2060,   0.0149, 0",
                "  A,   12, VAL,  5.1200,   2.4000,   0.6420, 1",
                "  A,   14, GLU,  1.2000,   0.5000,   0.1250, 2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    scores = parse_p2rank_residues_csv(csv_path, residue_map, len(struct.residues))
    assert scores[0] == pytest.approx(0.0149)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(0.6420)
    assert scores[3] == pytest.approx(0.0)
    assert scores[4] == pytest.approx(0.1250)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("chain, residue_label, score\nA, 10, 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="probability"):
        parse_p2rank_residues_csv(bad_csv, residue_map, len(struct.residues))


# ---------------------------------------------------------------------------
# Structure-dependent real-model integration tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_traditional_ml_real_solvers_on_tier1_sample_and_se3_invariance() -> None:
    if not ml_tool_path("envs/biophys/bin/fpocket").exists():
        pytest.skip("Local .tools/ ML binaries not provisioned")

    manifest_path = REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    r1_monomers = [
        e
        for e in manifest["entries"]
        if (REPO_ROOT / e["apo_cif_path"]).exists()
        and (e.get("apo_resolution_A") or 99.0) <= 2.5
        and len(e.get("apo_chains", [])) == 1
        and e.get("archetype") == "compact_globular"
    ]
    entry = min(r1_monomers, key=lambda e: int(e.get("n_residues_apo") or 9999))
    cif_path = REPO_ROOT / entry["apo_cif_path"]
    ortho_keys = list(entry["orthosteric_residues"])

    struct = load_and_clean_structure(cif_path)
    graph = build_structural_graph(struct)

    for scls in (FPocketPocketScoreSolver, FPocketDrugScoreSolver, P2RankSolver):
        canon_solver = scls(canonicalize=True)
        raw_solver = scls(canonicalize=False)

        out = canon_solver.solve(struct, graph, ortho_keys, seed=42)
        validated = SolverOutput.model_validate(out)
        arr = np.asarray(validated.residue_scores, dtype=np.float64)
        assert arr.shape == (len(struct.residues),)
        assert np.all(np.isfinite(arr))
        assert float(np.max(arr)) > float(np.min(arr))

        drift = measure_raw_vs_canonical_se3_drift(
            lambda s, rs=raw_solver: rs.solve(s, graph, ortho_keys, seed=42),
            lambda s, cs=canon_solver: cs.solve(s, graph, ortho_keys, seed=42),
            struct,
            seed=42,
        )
        assert drift["canonical_passed"] is True
        assert drift["canonicalized_se3_drift"] <= 1e-6
