"""Unit and integration tests mirroring ``src/allostery/dl/plm_foundation.py`` 1-to-1."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._learned_shared import ml_env_python, ml_tool_path
from allostery._shared import degrade_structure_to_r3, write_sequential_cleaned_pdb
from allostery.dl import DEEP_LEARNING_SOLVER_REGISTRY, DEEP_LEARNING_SOLVERS
from allostery.dl.plm_foundation import (
    AF2BindSolver,
    BindEmbed21Solver,
    CryptoBenchSolver,
    Seq2PocketCBSSolver,
    Seq2PocketSolver,
    UniSite1DSolver,
    compute_sliding_windows,
    parse_af2bind_payload,
)
from allostery.interface import AllostericSolver
from evalpipe.hygiene import CleanedStructure, GraphBundle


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


def test_seq2pocket_task_cbs_matches_subclass_metadata() -> None:
    """Direct ``Seq2PocketSolver(task='cbs')`` must carry CBS name, source, leakage, and checkpoints."""
    direct = Seq2PocketSolver(task="cbs")
    sub = Seq2PocketCBSSolver()
    assert direct.metadata == sub.metadata
    assert direct.metadata.solver_name == "seq2pocket_cbs"
    assert direct.metadata.training_source == "CryptoBench_ApoHolo_Seq2Pocket_CBS"
    assert direct.metadata.leakage_clean_targets == sub.metadata.leakage_clean_targets
    with pytest.raises(ValueError, match="'gbs' or 'cbs'"):
        Seq2PocketSolver(task="invalid")


def test_af2bind_metadata_r3_rejection_and_offline_parser(
    tmp_path: Path,
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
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
    assert "classification_note" in meta.hyperparameters
    assert all(not k.startswith("d2_") for k in meta.hyperparameters)
    assert solver._timeout_sec is None

    struct, _graph = make_two_chain_structure()
    r3_struct, r3_graph = degrade_structure_to_r3(struct)
    with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2"):
        solver.solve(r3_struct, r3_graph, [])

    rmap = write_sequential_cleaned_pdb(struct, tmp_path / "af2.pdb", ter_on_breaks=False)
    pdb_chains = list(dict.fromkeys(str(e["pdb_chain"]) for e in rmap))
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


@pytest.mark.requires_structures
def test_real_bindembed21_layer_b_invariance_and_r3(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    assert_se3_invariance: Callable[..., np.ndarray],
) -> None:
    if not ml_env_python("ml_torch").exists() or not ml_tool_path("repos/bindPredict/trained_models").exists():
        pytest.skip("BindEmbed21 toolchain not installed in .tools/")
    struct, graph, _ortho = reference_structure_r1
    solver = BindEmbed21Solver()
    orig = assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    out_r3 = solver.solve(s_r3, g_r3, [], seed=42)
    r3_arr = np.asarray(out_r3.residue_scores, dtype=np.float64)
    assert float(np.max(np.abs(orig - r3_arr))) <= 1e-6


@pytest.mark.requires_structures
def test_real_cryptobench_layer_b_invariance_and_r3(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    assert_se3_invariance: Callable[..., np.ndarray],
) -> None:
    if not ml_env_python("ml_tf2").exists() or not ml_tool_path("models/cryptobench/best_trained").exists():
        pytest.skip("CryptoBench toolchain not installed in .tools/")
    struct, graph, _ortho = reference_structure_r1
    solver = CryptoBenchSolver()
    orig = assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0
    assert float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    out_r3 = solver.solve(s_r3, g_r3, [], seed=42)
    r3_arr = np.asarray(out_r3.residue_scores, dtype=np.float64)
    assert float(np.max(np.abs(orig - r3_arr))) <= 1e-6
