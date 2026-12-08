"""Unit and integration tests for allostery.ml.pocket_ml and allostery.ml._shared."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from allostery.ml._shared import (
    TIER1_LEAKAGE_CLEAN_TARGETS,
    get_leakage_clean_targets,
    load_ml_manifest,
    measure_raw_vs_canonical_se3_drift,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    run_in_tempdir,
    write_cleaned_pdb,
)
from allostery.ml.pocket_ml import (
    AlloPredSolver,
    FPocketDrugScoreSolver,
    P2RankSolver,
    map_allopred_pocket_scores,
    parse_fpocket_drug_scores,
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
# Offline unit tests: _shared.py utilities
# ---------------------------------------------------------------------------


def test_ml_shared_manifest_fallback_and_env(tmp_path: Path) -> None:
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


def test_ml_shared_leakage_table_integrity() -> None:
    assert len(TIER1_LEAKAGE_CLEAN_TARGETS) == 11
    assert get_leakage_clean_targets("fpocket_drug_score") is None
    p2rank_clean = get_leakage_clean_targets("p2rank")
    assert p2rank_clean is not None and len(p2rank_clean) == 18
    allopred_clean = get_leakage_clean_targets("allopred")
    assert allopred_clean is not None and len(allopred_clean) == 14
    # Mutating returned copy must not mutate module-level constant
    p2rank_clean.append("MUTATED")
    assert len(TIER1_LEAKAGE_CLEAN_TARGETS["p2rank"] or []) == 18


def test_ml_shared_run_in_tempdir_and_se3_drift_helper() -> None:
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
# Offline unit tests: SolverMetadata contracts and R3 rejection
# ---------------------------------------------------------------------------


def test_m1_solver_metadata_contracts() -> None:
    fp = FPocketDrugScoreSolver()
    pr = P2RankSolver()
    ap = AlloPredSolver()

    for solver in (fp, pr, ap):
        assert isinstance(solver, AllostericSolver)
        assert solver.metadata.paradigm == "ml_dl"
        assert solver.metadata.track == "B"
        assert solver.metadata.uses_external_ml is True
        assert solver.metadata.hyperparameters["canonicalized_for_se3"] is True

    assert fp.metadata.solver_name == "fpocket_drug_score"
    assert fp.metadata.training_source == "Hybrid_Geometric_RF"
    assert fp.metadata.uses_orthosteric_seed is False
    assert fp.metadata.leakage_clean_targets is None

    assert pr.metadata.solver_name == "p2rank"
    assert pr.metadata.training_source == "Crystal_Holo_PDBbind_Coach"
    assert pr.metadata.uses_orthosteric_seed is False
    assert pr.metadata.leakage_clean_targets is not None
    assert len(pr.metadata.leakage_clean_targets) == 18

    assert ap.metadata.solver_name == "allopred"
    assert ap.metadata.training_source == "Crystal_Holo_ASD"
    assert ap.metadata.uses_orthosteric_seed is True
    assert ap.metadata.leakage_clean_targets is not None
    assert len(ap.metadata.leakage_clean_targets) == 14


def test_m1_solvers_reject_r3_and_allopred_handles_empty_seed() -> None:
    r3_struct, r3_graph = _make_synthetic_structure(n_residues=8, tier=ResolutionTier.R3)
    for solver in (FPocketDrugScoreSolver(), P2RankSolver(), AlloPredSolver()):
        with pytest.raises(RuntimeError, match="Tier R3"):
            solver.solve(r3_struct, r3_graph, ["A:10"])

    r1_struct, r1_graph = _make_synthetic_structure(n_residues=8, tier=ResolutionTier.R1)
    ap = AlloPredSolver()
    out = ap.solve(r1_struct, r1_graph, [])
    validated = SolverOutput.model_validate(out)
    assert validated.residue_scores == [0.0] * 8


# ---------------------------------------------------------------------------
# Offline unit tests: parsers and pocket-to-residue mapping
# ---------------------------------------------------------------------------


def test_parse_fpocket_drug_scores_uses_header_1_not_header_0(tmp_path: Path) -> None:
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

    scores, n_pockets = parse_fpocket_drug_scores(out_dir, residue_map, len(struct.residues))
    assert n_pockets == 2
    assert scores[0] == pytest.approx(0.25)
    # Residue index 1 (resseq 11) overlaps pocket 1 (0.25) and pocket 2 (0.72) -> max = 0.72
    assert scores[1] == pytest.approx(0.72)
    assert scores[2] == pytest.approx(0.72)
    assert scores[3] == pytest.approx(0.0)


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


def test_map_allopred_pocket_scores() -> None:
    # Positive SVM scores -> non-pocket background is 0.0
    pos = map_allopred_pocket_scores([0.95, 0.40], [[0, 1], [1, 2]], 5)
    assert pos[0] == pytest.approx(0.95)
    assert pos[1] == pytest.approx(0.95)
    assert pos[2] == pytest.approx(0.40)
    assert pos[3] == pytest.approx(0.0)
    assert pos[4] == pytest.approx(0.0)

    # Negative SVM scores -> non-pocket background is strictly below min pocket score
    neg = map_allopred_pocket_scores([0.20, -0.50], [[0], [2]], 4)
    assert neg[0] == pytest.approx(0.20)
    assert neg[2] == pytest.approx(-0.50)
    assert neg[1] < neg[2]
    assert neg[3] < neg[2]

    # Empty pockets -> zeros
    empty = map_allopred_pocket_scores([], [], 4)
    assert np.allclose(empty, 0.0)

    with pytest.raises(ValueError, match="must match"):
        map_allopred_pocket_scores([0.5], [[0], [1]], 4)


# ---------------------------------------------------------------------------
# Structure-dependent real-model integration tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_m1_real_solvers_on_tier1_sample_and_se3_invariance() -> None:
    cif_path = REPO_ROOT / "data" / "benchmarks" / "structures" / "pdb_00001nh7.cif"
    if not cif_path.exists():
        pytest.skip("1NH7 mmCIF not present locally")
    if not ml_tool_path("envs/biophys/bin/fpocket").exists():
        pytest.skip("Local .tools/ ML binaries not provisioned")

    manifest_path = REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next(e for e in manifest["entries"] if e["apo_pdb"].upper() == "1NH7")
    ortho_keys = list(entry["orthosteric_residues"])

    struct = load_and_clean_structure(cif_path)
    graph = build_structural_graph(struct)

    for scls in (FPocketDrugScoreSolver, P2RankSolver, AlloPredSolver):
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
