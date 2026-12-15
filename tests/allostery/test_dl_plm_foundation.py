"""Unit and real-model fidelity tests for Pure Deep Learning pLM & Foundation Model solvers.

Mirrors ``src/allostery/dl/plm_foundation.py`` 1-to-1:
- Offline tests (default ``make check-ci``) validate metadata, leakage-clean target
  lists, sequence extraction, and sliding-window coverage (>1022 aa) without requiring
  ``.tools/`` or mmCIF structures.
- ``@pytest.mark.requires_structures`` tests run real-model Layer B checks on ``1BTL``,
  SE(3)+permutation invariance (``<= 1e-6``), and R3 Cα-only behavior strictly
  sequentially (respecting the 24 GB RAM guard for ProtT5-XL and ESM2-3B).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._learned_shared import (
    REPO_ROOT,
    apply_se3_permutation,
    degrade_structure_to_r3,
    ml_env_python,
    ml_tool_path,
)
from allostery.dl import DEEP_LEARNING_SOLVER_REGISTRY, DEEP_LEARNING_SOLVERS
from allostery.dl.plm_foundation import (
    AF2BindSolver,
    BindEmbed21Solver,
    CryptoBenchSolver,
    Seq2PocketCBSSolver,
    Seq2PocketSolver,
    UniSite1DSolver,
    _write_af2bind_sequential_pdb,
    compute_sliding_windows,
    extract_canonical_chain_sequences,
    parse_af2bind_payload,
    three_to_one,
)
from allostery.interface import AllostericSolver
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.models import ResidueInfo, ResolutionTier


def _make_synthetic_structure(
    *,
    r3_ca_only: bool = False,
) -> tuple[CleanedStructure, GraphBundle]:
    """Create a tiny two-chain deterministic CleanedStructure for offline unit tests."""
    specs = [
        ("B", 10, "", "ALA", np.array([0.0, 0.0, 0.0])),
        ("B", 11, "", "MSE", np.array([3.8, 0.4, 0.1])),
        ("A", 5, "", "SER", np.array([10.0, 2.0, -1.0])),
        ("A", 6, "", "TPO", np.array([13.6, 3.1, -0.4])),
        ("A", 7, "", "SEC", np.array([17.1, 1.9, 0.5])),
        ("A", 8, "", "GLY", np.array([20.5, 3.4, 1.2])),
    ]
    residues: list[ResidueInfo] = []
    heavy_atoms: list[list[tuple[str, str, np.ndarray]]] = []
    ca_coords = np.zeros((len(specs), 3), dtype=np.float64)

    for i, (ch, seq_id, icode, comp, ca) in enumerate(specs):
        key = f"{ch}:{seq_id}{icode}"
        ca_coords[i] = ca
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_id,
                ins_code=icode,
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                rsasa=0.5,
                ca_neighbors_10a=2,
                z_b=0.0,
            )
        )
        if r3_ca_only:
            heavy_atoms.append([("CA", "C", ca.copy())])
        else:
            heavy_atoms.append(
                [
                    ("N", "N", ca + np.array([-1.2, 0.8, 0.0])),
                    ("CA", "C", ca.copy()),
                    ("C", "C", ca + np.array([1.3, -0.7, 0.2])),
                    ("O", "O", ca + np.array([1.8, -1.7, 0.4])),
                ]
            )

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    n = len(specs)
    struct = CleanedStructure(
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic test protein",
        resolution_tier=ResolutionTier.R3 if r3_ca_only else ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=ca_coords.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 2, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms,
    )
    graph = build_structural_graph(struct)
    return struct, graph


# ---------------------------------------------------------------------------
# Offline metadata & contract tests (run in make check-ci)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("solver_cls", "expected_name", "expected_source", "expected_r3", "expected_r3_policy"),
    [
        (BindEmbed21Solver, "bindembed21", "PLM_ProtT5_BioLiP_DevSet1014", True, "sequence_only"),
        (CryptoBenchSolver, "cryptobench", "CryptoBench_ApoHolo", True, "sequence_only"),
        (UniSite1DSolver, "unisite_1d", "UniSite_DS_UniProt_CrossStructure", True, "sequence_only"),
        (Seq2PocketSolver, "seq2pocket", "scPDB_enhanced_CryptoBench_Seq2Pocket", True, "native_ca"),
        (Seq2PocketCBSSolver, "seq2pocket_cbs", "CryptoBench_ApoHolo_Seq2Pocket_CBS", True, "native_ca"),
    ],
)
def test_plm_solver_metadata_and_protocol(
    solver_cls: type[Any],
    expected_name: str,
    expected_source: str,
    expected_r3: bool,
    expected_r3_policy: str,
) -> None:
    solver = solver_cls()
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == expected_name
    assert meta.paradigm == "ml_dl"
    assert meta.taxonomy_group == "deep_learning"
    assert meta.track == "B"
    assert meta.uses_external_ml is True
    assert meta.uses_custom_graph is True
    assert meta.uses_orthosteric_seed is False
    assert meta.training_source == expected_source
    assert meta.r3_policy == expected_r3_policy
    assert meta.hyperparameters["R3_ca_compatible"] is expected_r3
    assert "checkpoint_sha256" in meta.hyperparameters
    assert isinstance(meta.hyperparameters["checkpoint_sha256"], dict)
    assert len(meta.hyperparameters["checkpoint_sha256"]) >= 1


def test_af2bind_metadata_r3_rejection_and_offline_parser(tmp_path: Path) -> None:
    assert "af2bind" in DEEP_LEARNING_SOLVERS
    assert DEEP_LEARNING_SOLVER_REGISTRY["af2bind"] is AF2BindSolver
    assert len(DEEP_LEARNING_SOLVERS) == 13

    solver = AF2BindSolver()
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == "af2bind"
    assert meta.paradigm == "ml_dl"
    assert meta.taxonomy_group == "deep_learning"
    assert meta.hybrid_subtype is None
    assert meta.track == "B"
    assert meta.uses_orthosteric_seed is False
    assert meta.uses_custom_graph is True
    assert meta.uses_external_ml is True
    assert meta.r3_policy == "unsupported"
    assert meta.uses_se3_canonicalization is True
    assert solver._timeout_sec is None

    struct, _graph = _make_synthetic_structure()
    r3_struct, r3_graph = degrade_structure_to_r3(struct)
    with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2"):
        solver.solve(r3_struct, r3_graph, [])

    rmap, pdb_chains = _write_af2bind_sequential_pdb(struct, tmp_path / "af2.pdb")
    assert pdb_chains == ["A", "B"]
    assert len(rmap) == len(struct.residues)
    payload = {
        "mode": "joint",
        "n_residues": 2,
        "residues": [
            {"chain": rmap[0]["pdb_chain"], "resseq": rmap[0]["resseq"], "score": 0.91},
            {"chain": rmap[-1]["pdb_chain"], "resseq": rmap[-1]["resseq"], "score": 0.42},
        ],
    }
    scores = parse_af2bind_payload(payload, rmap, len(struct.residues))
    assert np.all(np.isfinite(scores))
    assert scores[rmap[0]["idx"]] == pytest.approx(0.91)
    assert scores[rmap[-1]["idx"]] == pytest.approx(0.42)


def test_three_to_one_and_canonical_chain_sequences() -> None:
    assert three_to_one("ALA") == "A"
    assert three_to_one("MSE") == "M"
    assert three_to_one("TPO") == "T"
    assert three_to_one("SEC", replace_rare_with_x=True) == "X"
    assert three_to_one("SEC", replace_rare_with_x=False) == "U"
    assert three_to_one("UNK") == "X"

    struct, _ = _make_synthetic_structure()
    chains = extract_canonical_chain_sequences(struct, replace_rare_with_x=True)
    assert [c["chain"] for c in chains] == ["A", "B"]
    assert chains[0]["sequence"] == "STXG"
    assert chains[0]["orig_indices"] == [2, 3, 4, 5]
    assert chains[1]["sequence"] == "AM"
    assert chains[1]["orig_indices"] == [0, 1]

    # Permutation invariance of canonical sequence extraction
    xform, perm, _inv_perm = apply_se3_permutation(struct, seed=77)
    chains_p = extract_canonical_chain_sequences(xform, replace_rare_with_x=True)
    assert [c["chain"] for c in chains_p] == ["A", "B"]
    assert [c["sequence"] for c in chains_p] == ["STXG", "AM"]
    for c_orig, c_perm in zip(chains, chains_p):
        mapped_back = [int(perm[i]) for i in c_perm["orig_indices"]]
        assert mapped_back == c_orig["orig_indices"]


def test_sliding_windows_short_and_long_chains() -> None:
    assert compute_sliding_windows(0) == []
    assert compute_sliding_windows(263) == [(0, 263)]
    assert compute_sliding_windows(1022) == [(0, 1022)]

    for length in (1023, 1500, 2500):
        windows = compute_sliding_windows(length, max_window=1022, stride=512)
        assert len(windows) >= 2
        covered = np.zeros(length, dtype=np.int64)
        for s, e in windows:
            assert 0 <= s < e <= length
            assert (e - s) <= 1022
            covered[s:e] += 1
        assert np.all(covered >= 1)


# ---------------------------------------------------------------------------
# Real-model Layer B, SE(3)+permutation, and R3 tests (sequential for 24 GB RAM)
# ---------------------------------------------------------------------------


def _load_1btl() -> tuple[CleanedStructure, GraphBundle]:
    cif: Path = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
    if not cif.exists():
        pytest.skip("Layer B 1BTL.cif not present locally")
    struct = load_and_clean_structure(cif)
    return struct, build_structural_graph(struct)


def _assert_se3_invariance(solver: Any, struct: CleanedStructure, graph: GraphBundle) -> np.ndarray:
    out_orig = solver.solve(struct, graph, [], seed=42)
    orig = np.asarray(out_orig.residue_scores, dtype=np.float64)
    assert orig.shape == (len(struct.residues),)
    assert np.all(np.isfinite(orig))
    assert float(np.std(orig)) > 0.0

    struct_p, _perm, inv_perm = apply_se3_permutation(struct, seed=42)
    graph_p = build_structural_graph(struct_p)
    out_perm = solver.solve(struct_p, graph_p, [], seed=42)
    realigned = np.asarray(out_perm.residue_scores, dtype=np.float64)[inv_perm]
    drift = float(np.max(np.abs(orig - realigned)))
    assert drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={drift:.3e} > 1e-6"
    return orig


@pytest.mark.requires_structures
def test_real_bindembed21_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_torch").exists() or not ml_tool_path("repos/bindPredict/trained_models").exists():
        pytest.skip("BindEmbed21 toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = BindEmbed21Solver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    out_r3 = solver.solve(s_r3, g_r3, [], seed=42)
    r3_arr = np.asarray(out_r3.residue_scores, dtype=np.float64)
    assert float(np.max(np.abs(orig - r3_arr))) <= 1e-6


@pytest.mark.requires_structures
def test_real_cryptobench_layer_b_invariance_and_r3() -> None:
    if not ml_env_python("ml_tf2").exists() or not ml_tool_path("models/cryptobench/best_trained").exists():
        pytest.skip("CryptoBench toolchain not installed in .tools/")
    struct, graph = _load_1btl()
    solver = CryptoBenchSolver()
    orig = _assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    out_r3 = solver.solve(s_r3, g_r3, [], seed=42)
    r3_arr = np.asarray(out_r3.residue_scores, dtype=np.float64)
    assert float(np.max(np.abs(orig - r3_arr))) <= 1e-6
