"""Unit and integration tests mirroring ``src/allostery/dl/foundation_models.py`` 1-to-1."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._ml_runtime import ml_env_python, ml_tool_path
from allostery._shared import degrade_structure_to_r3, write_sequential_cleaned_pdb
from allostery.dl import (
    DEEP_LEARNING_SOLVER_REGISTRY,
    DEEP_LEARNING_SOLVERS,
    DL_SOLVER_REGISTRY,
)
from allostery.dl import foundation_models as fm
from allostery.dl.foundation_models import (
    AF2BindSolver,
    BindEmbed21Solver,
    CryptoBenchSolver,
    Seq2PocketCBSSolver,
    Seq2PocketSolver,
    UniSite1DSolver,
    apply_seq2pocket_smoothing_gate,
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
    assert meta.hardware_tier == "classical_cpu_gpu"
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
    assert "model_scale_note" in direct.metadata.hyperparameters
    assert "upstream_layer_c_note" in direct.metadata.hyperparameters
    with pytest.raises(ValueError, match="'gbs' or 'cbs'"):
        Seq2PocketSolver(task="invalid")


def test_seq2pocket_smoothing_gate_never_promotes_below_threshold() -> None:
    """Spatial smoother only promotes residues when p_sm > 0.4 and p_sm > out_p[i]."""
    base = np.array([0.10, 0.20, 0.20, 0.80, 0.05], dtype=np.float64)
    smooth = np.array([0.35, 0.40, 0.65, 0.55, 0.4001], dtype=np.float64)
    gated = apply_seq2pocket_smoothing_gate(base, smooth, smoothing_threshold=0.4)
    assert gated.tolist() == pytest.approx([0.10, 0.20, 0.65, 0.80, 0.4001])
    assert "SMOOTHING_DECISION_THRESHOLD" in fm._SEQ2POCKET_WORKER_SCRIPT
    assert "p_sm > sm_thr and p_sm > out_p[i]" in fm._SEQ2POCKET_WORKER_SCRIPT


def test_af2bind_metadata_r3_rejection_and_offline_parser(
    tmp_path: Path,
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    assert "af2bind" in DEEP_LEARNING_SOLVERS
    assert DEEP_LEARNING_SOLVER_REGISTRY is DL_SOLVER_REGISTRY
    assert DEEP_LEARNING_SOLVER_REGISTRY["af2bind"] is AF2BindSolver
    assert len(DEEP_LEARNING_SOLVERS) >= 1
    assert "write_sequential_cleaned_pdb" not in fm.__all__

    solver = AF2BindSolver()
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == "af2bind"
    assert meta.paradigm == "ml_dl"
    assert meta.taxonomy_group == "deep_learning"
    assert meta.hybrid_subtype is None
    assert meta.hardware_tier == "classical_cpu_gpu"
    assert meta.track == "B"
    assert meta.uses_orthosteric_seed is False
    assert meta.uses_custom_graph is True
    assert meta.uses_external_ml is True
    assert meta.r3_policy == "unsupported"
    assert meta.uses_se3_canonicalization is True
    assert meta.raw_native_se3_drift == pytest.approx(0.518255)
    assert "raw_native_se3_drift_ref" in meta.hyperparameters
    assert "classification_note" in meta.hyperparameters
    assert "upstream_layer_c_sidechain_note" in meta.hyperparameters
    assert "backbone_pretraining_cutoff" in meta.hyperparameters
    assert "attempt_8_2k_lam0-03.zip" not in meta.hyperparameters["checkpoint_sha256"]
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


def test_af2bind_xla_env_and_preserve_order_hygiene(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """AF2BIND propagates XLA determinism/memory env flags and preserve_order."""
    import json
    import subprocess

    struct, graph = make_two_chain_structure(r3_ca_only=False)
    fake_py = tmp_path / "envs" / "af2bind" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    af_params = tmp_path / "models" / "af2bind" / "af_params"
    af_params.mkdir(parents=True)
    (af_params / "params_model_1_ptm.npz").write_bytes(b"params")
    af2bind_params = tmp_path / "models" / "af2bind" / "af2bind_params"
    (af2bind_params / "attempt_7_2k_lam0-03").mkdir(parents=True)

    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(tmp_path))
    monkeypatch.setenv("ALLOSTERY_REMOTE_ROOT", str(tmp_path))
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    captured_env: dict[str, str] = {}
    seen_preserve: list[bool] = []
    orig_write = fm.write_cleaned_pdb

    def _spy_write(s: CleanedStructure, pdb_path: Path, **kwargs: Any) -> Any:
        seen_preserve.append(bool(kwargs.get("preserve_order", False)))
        return orig_write(s, pdb_path, **kwargs)

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_env.update({str(k): str(v) for k, v in (kwargs.get("env") or {}).items()})
        out_json = Path(cmd[-1])
        out_json.write_text(
            json.dumps(
                {
                    "mode": "joint",
                    "n_residues": 1,
                    "residues": [{"chain": "A", "resseq": 1, "score": 0.77}],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(fm, "write_cleaned_pdb", _spy_write)
    monkeypatch.setattr(fm.subprocess, "run", _fake_run)

    out_raw = AF2BindSolver(
        af2bind_python=fake_py,
        af_params_dir=af_params,
        af2bind_params_dir=af2bind_params,
        jax_cache_dir=tmp_path / "jax_cache",
        canonicalize_se3=False,
    ).solve(struct, graph, [])
    out_can = AF2BindSolver(
        af2bind_python=fake_py,
        af_params_dir=af_params,
        af2bind_params_dir=af2bind_params,
        jax_cache_dir=tmp_path / "jax_cache",
        canonicalize_se3=True,
    ).solve(struct, graph, [])

    assert seen_preserve == [True, False]
    assert captured_env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert "--xla_gpu_deterministic_ops=true" in captured_env["XLA_FLAGS"]
    assert captured_env["TRANSFORMERS_OFFLINE"] == "1"
    assert captured_env["HF_HUB_OFFLINE"] == "1"
    assert captured_env["WANDB_MODE"] == "disabled"
    assert max(out_raw.residue_scores) == pytest.approx(0.77)
    assert max(out_can.residue_scores) == pytest.approx(0.77)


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
