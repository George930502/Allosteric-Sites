"""Unit tests mirroring ``src/allostery/_ml_runtime.py`` 1-to-1."""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from allostery import _ml_runtime
from allostery._ml_runtime import (
    TIER1_LEAKAGE_CLEAN_TARGETS,
    TIER1_STRICT_L0_CLEAN_TARGETS,
    UNISITE_EMBED_SEQ_SNIPPET,
    VERIFIED_CHECKPOINT_SHA256,
    extract_canonical_chain_sequences,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    get_strict_l0_clean_targets,
    get_tier1_leakage_clean_targets,
    get_tier1_strict_l0_clean_targets,
    get_verified_checkpoint_sha256,
    load_ml_manifest,
    measure_raw_vs_canonical_se3_drift,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    resolve_openbabel_datadir,
    resolve_repo_path,
    three_to_one,
)
from allostery._shared import REPO_ROOT, apply_se3_permutation
from allostery.registry import get_solvers
from evalpipe.hygiene import CleanedStructure, GraphBundle


def test_ml_runtime_never_imports_classical_and_has_no_dead_shared_reexports() -> None:
    """Architectural lock: ``_ml_runtime.py`` never imports classical modules or dead ``_shared`` re-exports."""
    src = (REPO_ROOT / "src" / "allostery" / "_ml_runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("allostery.classical"), f"_ml_runtime.py must not import {node.module}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("allostery.classical")
    for dead_reexport in (
        "DEFAULT_SOLVER_TIMEOUT_SEC",
        "REPO_ROOT",
        "apply_se3_permutation",
        "biophys_python_path",
        "build_pdb_residue_lookup",
        "canonical_permutation",
        "canonicalize_se3_structure",
        "degrade_structure_to_r3",
        "resolve_orthosteric_indices",
        "resolve_solver_timeout_sec",
        "resolve_tool",
        "structure_coord_hash",
        "write_cleaned_pdb",
    ):
        assert dead_reexport not in _ml_runtime.__all__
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
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
    assert env["WANDB_MODE"] == "disabled"
    assert env["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["CUSTOM_FLAG"] == "1"

    assert ml_env_python("ml_torch").as_posix().endswith("envs/ml_torch/bin/python")
    assert ml_tool_path("p2rank/p2rank_2.5.1/prank").as_posix().endswith("p2rank/p2rank_2.5.1/prank")

    # resolve_repo_path prefers repos/<name>, falls back to tools/<name>
    tools_only = tmp_path / "t_root"
    (tools_only / "tools" / "DeepPocket").mkdir(parents=True)
    assert resolve_repo_path("DeepPocket", root=tools_only) == tools_only / "tools" / "DeepPocket"
    (tools_only / "repos" / "DeepPocket").mkdir(parents=True)
    assert resolve_repo_path("DeepPocket", root=tools_only) == tools_only / "repos" / "DeepPocket"

    # resolve_openbabel_datadir finds 3.1.1 or latest subdir cleanly
    fake_env = tmp_path / "env_root"
    assert resolve_openbabel_datadir(fake_env) is None
    ob_310 = fake_env / "share" / "openbabel" / "3.1.0"
    ob_310.mkdir(parents=True)
    assert resolve_openbabel_datadir(fake_env) == ob_310
    ob_311 = fake_env / "share" / "openbabel" / "3.1.1"
    ob_311.mkdir(parents=True)
    assert resolve_openbabel_datadir(fake_env) == ob_311


def test_all_learned_solvers_have_checkpoint_sha256_without_local_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Clean-checkout CI proof: EVERY learned solver has non-empty checkpoint_sha256 without .tools/."""
    nonexistent_tools = tmp_path / "missing_tools_dir"
    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(nonexistent_tools))
    assert load_ml_manifest() == {}

    all_solvers = get_solvers(include_sanity=False)
    learned_names: set[str] = set()
    for name, cls in all_solvers.items():
        solver = cls()
        if solver.metadata.uses_external_ml:
            learned_names.add(name)
            ckpts = solver.metadata.hyperparameters.get("checkpoint_sha256")
            assert isinstance(ckpts, dict) and len(ckpts) >= 1, (
                f"Learned solver {name!r} has empty checkpoint_sha256 on clean checkout!"
            )
            assert name in VERIFIED_CHECKPOINT_SHA256
            assert get_model_checkpoint_sha256(name) == VERIFIED_CHECKPOINT_SHA256[name]

    assert len(learned_names) >= 1
    assert set(VERIFIED_CHECKPOINT_SHA256) == learned_names
    # Unused attempt_8 checkpoint must not be recorded for af2bind
    assert "attempt_8_2k_lam0-03.zip" not in VERIFIED_CHECKPOINT_SHA256["af2bind"]
    assert "attempt_7_2k_lam0-03.zip" in VERIFIED_CHECKPOINT_SHA256["af2bind"]


def test_provenance_catalog_integrity_and_defensive_copies() -> None:
    catalog_path = REPO_ROOT / "src" / "allostery" / "data" / "solver_provenance_catalog.json"
    assert catalog_path.is_file()

    learned_names = {name for name, cls in get_solvers(include_sanity=False).items() if cls().metadata.uses_external_ml}
    assert len(learned_names) >= 1
    assert "vnegnn" not in TIER1_LEAKAGE_CLEAN_TARGETS
    assert "vnegnn" not in TIER1_STRICT_L0_CLEAN_TARGETS
    assert set(TIER1_LEAKAGE_CLEAN_TARGETS) == learned_names
    assert set(TIER1_STRICT_L0_CLEAN_TARGETS) == learned_names
    assert set(VERIFIED_CHECKPOINT_SHA256) == learned_names

    tier1_manifest = json.loads((REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8"))
    assert tier1_manifest["version"] == "1.3"
    valid_v13_ids = {entry["target_id"] for entry in tier1_manifest["entries"]}
    assert len(valid_v13_ids) >= 1

    pruned_legacy_ids = {"1B4A_1B4B_ARG", "7DE1_7UXZ_GKP"}

    for key in sorted(learned_names):
        l23_list = get_leakage_clean_targets(key) or []
        l0_list = get_strict_l0_clean_targets(key) or []
        assert len(l23_list) >= 1, f"{key}: empty L2/L3 clean target list"
        assert len(l0_list) >= 1, f"{key}: empty Strict-L0 clean target list"
        assert l23_list == sorted(set(l23_list)), f"{key}: L2/L3 list not sorted/unique"
        assert l0_list == sorted(set(l0_list)), f"{key}: Strict-L0 list not sorted/unique"
        assert set(l23_list) <= valid_v13_ids
        assert set(l0_list) <= set(l23_list)
        assert not (set(l23_list) & pruned_legacy_ids)

    # Returned structures must be defensive copies
    p2rank_clean = get_leakage_clean_targets("p2rank")
    assert p2rank_clean is not None
    orig_len = len(p2rank_clean)
    p2rank_clean.append("MUTATED")
    assert len(TIER1_LEAKAGE_CLEAN_TARGETS["p2rank"]) == orig_len

    all_l23 = get_tier1_leakage_clean_targets()
    all_l0 = get_tier1_strict_l0_clean_targets()
    all_ckpts = get_verified_checkpoint_sha256()
    assert all(isinstance(v, tuple) for v in all_l23.values())
    assert all(isinstance(v, tuple) for v in all_l0.values())
    all_l23["injected"] = ("FAKE",)
    all_ckpts["p2rank"]["injected"] = "deadbeef"
    assert "injected" not in TIER1_LEAKAGE_CLEAN_TARGETS
    assert "injected" not in VERIFIED_CHECKPOINT_SHA256["p2rank"]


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
