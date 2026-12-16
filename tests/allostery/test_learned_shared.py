"""Unit tests mirroring ``src/allostery/_learned_shared.py`` 1-to-1."""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from allostery import _learned_shared
from allostery._learned_shared import (
    REPO_ROOT,
    TIER1_LEAKAGE_CLEAN_TARGETS,
    TIER1_STRICT_L0_CLEAN_TARGETS,
    UNISITE_EMBED_SEQ_SNIPPET,
    VERIFIED_CHECKPOINT_SHA256,
    extract_canonical_chain_sequences,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    get_strict_l0_clean_targets,
    load_ml_manifest,
    measure_raw_vs_canonical_se3_drift,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    three_to_one,
)
from allostery._shared import apply_se3_permutation
from allostery.registry import get_solvers
from evalpipe.hygiene import CleanedStructure, GraphBundle


def test_learned_shared_never_imports_classical() -> None:
    """Architectural lock: ``_learned_shared.py`` imports ONLY from ``allostery._shared``."""
    src = (REPO_ROOT / "src" / "allostery" / "_learned_shared.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("allostery.classical"), (
                f"_learned_shared.py must not import {node.module}"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("allostery.classical")
    assert not hasattr(_learned_shared, "run_in_tempdir")
    assert "def _embed_seq" in UNISITE_EMBED_SEQ_SNIPPET


def test_manifest_fallback_and_env(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent_manifest.json"
    assert load_ml_manifest(missing) == {}

    sample_manifest = tmp_path / "manifest.json"
    sample_manifest.write_text(json.dumps({"models": {"p2rank": {"status": "READY"}}}), encoding="utf-8")
    loaded = load_ml_manifest(sample_manifest)
    assert loaded["models"]["p2rank"]["status"] == "READY"

    env = ml_cache_env({"CUSTOM_FLAG": "1"})
    assert env["HF_HOME"].endswith("models/hf_cache")
    assert env["TORCH_HOME"].endswith("models/torch_cache")
    assert env["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["CUSTOM_FLAG"] == "1"

    assert ml_env_python("ml_torch").as_posix().endswith("envs/ml_torch/bin/python")
    assert ml_tool_path("p2rank/p2rank_2.5.1/prank").as_posix().endswith(
        "p2rank/p2rank_2.5.1/prank"
    )


def test_all_learned_solvers_have_checkpoint_sha256_without_local_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Clean-checkout CI proof: EVERY learned solver has non-empty checkpoint_sha256 without .tools/."""
    nonexistent_tools = tmp_path / "missing_tools_dir"
    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(nonexistent_tools))
    assert load_ml_manifest() == {}

    all_solvers = get_solvers(include_sanity=False)
    learned_names: list[str] = []
    for name, cls in all_solvers.items():
        solver = cls()
        if solver.metadata.uses_external_ml:
            learned_names.append(name)
            ckpts = solver.metadata.hyperparameters.get("checkpoint_sha256")
            assert isinstance(ckpts, dict) and len(ckpts) >= 1, (
                f"Learned solver {name!r} has empty checkpoint_sha256 on clean checkout!"
            )
            assert name in VERIFIED_CHECKPOINT_SHA256
            assert get_model_checkpoint_sha256(name) == VERIFIED_CHECKPOINT_SHA256[name]

    # 3 Traditional ML + 13 Deep Learning + 5 Learned Hybrid = 21 learned solvers
    assert len(learned_names) == 21


def test_leakage_table_integrity_and_unified_vn_egnn_slug() -> None:
    expected_keys = {
        "fpocket",
        "fpocket_drug_score",
        "p2rank",
        "allopred",
        "pocketminer",
        "pesto",
        "grasp",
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
    assert "vnegnn" not in TIER1_LEAKAGE_CLEAN_TARGETS
    assert "vnegnn" not in TIER1_STRICT_L0_CLEAN_TARGETS
    assert set(TIER1_LEAKAGE_CLEAN_TARGETS) == expected_keys
    assert set(TIER1_STRICT_L0_CLEAN_TARGETS) == expected_keys

    tier1_manifest = json.loads(
        (REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8")
    )
    assert tier1_manifest["version"] == "1.2"
    valid_v12_ids = {entry["target_id"] for entry in tier1_manifest["entries"]}
    assert len(valid_v12_ids) == 25

    assert len(get_leakage_clean_targets("fpocket") or []) == 11
    assert len(get_leakage_clean_targets("fpocket_drug_score") or []) == 11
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
    assert len(get_leakage_clean_targets("p2rank") or []) == 23
    assert len(get_leakage_clean_targets("allopred") or []) == 23

    for key in expected_keys:
        l23_list = get_leakage_clean_targets(key) or []
        l0_list = get_strict_l0_clean_targets(key) or []
        assert l23_list == sorted(set(l23_list)), f"{key}: L2/L3 list not sorted/unique"
        assert l0_list == sorted(set(l0_list)), f"{key}: Strict-L0 list not sorted/unique"
        assert set(l23_list) <= valid_v12_ids
        assert set(l0_list) <= set(l23_list)

    # Returned list must be a defensive copy
    p2rank_clean = get_leakage_clean_targets("p2rank")
    assert p2rank_clean is not None
    orig_len = len(p2rank_clean)
    p2rank_clean.append("MUTATED")
    assert len(TIER1_LEAKAGE_CLEAN_TARGETS["p2rank"] or []) == orig_len


def test_three_to_one_and_canonical_chain_sequences(
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    assert three_to_one("ALA") == "A"
    assert three_to_one("MSE") == "M"
    assert three_to_one("TPO") == "T"
    assert three_to_one("SEC", replace_rare_with_x=True) == "X"
    assert three_to_one("SEC", replace_rare_with_x=False) == "U"
    assert three_to_one("UNK") == "X"

    struct, _ = make_two_chain_structure()
    chains = extract_canonical_chain_sequences(struct, replace_rare_with_x=True)
    assert [c["chain"] for c in chains] == ["A", "B"]
    assert chains[0]["sequence"] == "STXG"
    assert chains[0]["orig_indices"] == [2, 3, 4, 5]
    assert chains[1]["sequence"] == "AM"
    assert chains[1]["orig_indices"] == [0, 1]

    xform, perm, _ = apply_se3_permutation(struct, seed=77)
    chains_p = extract_canonical_chain_sequences(xform, replace_rare_with_x=True)
    assert [c["sequence"] for c in chains_p] == ["STXG", "AM"]
    for c_orig, c_perm in zip(chains, chains_p):
        assert [int(perm[i]) for i in c_perm["orig_indices"]] == c_orig["orig_indices"]


def test_measure_raw_vs_canonical_se3_drift(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=8)

    def _coord_sensitive(s: CleanedStructure) -> np.ndarray:
        return np.asarray([float(r.ca_xyz[0]) for r in s.residues], dtype=np.float64)

    def _invariant(s: CleanedStructure) -> np.ndarray:
        return np.asarray([float(r.auth_seq_id) / 100.0 for r in s.residues], dtype=np.float64)

    res = measure_raw_vs_canonical_se3_drift(_coord_sensitive, _invariant, struct, seed=42)
    assert res["raw_native_se3_drift"] > 1e-3
    assert res["raw_passed"] is False
    assert res["canonicalized_se3_drift"] <= 1e-12
    assert res["canonical_passed"] is True
