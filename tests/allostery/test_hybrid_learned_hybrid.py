"""Unit and integration tests for allostery.hybrid.learned_hybrid.

Mirrors ``src/allostery/hybrid/learned_hybrid.py`` 1-to-1, testing all 5 active
learned-hybrid solvers (``AlloPredSolver``, ``DeepPocketSolver``, ``MEFAlloSiteSolver``,
``DeepAlloSolver``, ``IFSiteSolver``) and the ``HYBRID_SOLVER_REGISTRY``.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery import _shared
from allostery._ml_runtime import (
    measure_raw_vs_canonical_se3_drift,
    ml_env_python,
    ml_tool_path,
)
from allostery._shared import degrade_structure_to_r3, write_sequential_cleaned_pdb
from allostery.classical import CLASSICAL_SOLVER_REGISTRY
from allostery.hybrid import (
    HYBRID_ACTIVE_SOLVERS,
    HYBRID_HCMD_SOLVERS,
    HYBRID_HMD_SOLVERS,
    HYBRID_SOLVER_REGISTRY,
    learned_hybrid,
)
from allostery.hybrid.learned_hybrid import (
    AlloPredSolver,
    DeepAlloSolver,
    DeepPocketSolver,
    IFSiteSolver,
    MEFAlloSiteSolver,
    build_backbone_coords_per_chain,
    deterministic_fpocket_volume,
    map_allopred_pocket_scores,
    parse_deeppocket_payload,
    parse_fpocket_19_features,
    parse_fpocket_pocket_residues,
    parse_mef_allosite_payload,
    project_pocket_scores_to_residues,
)
from allostery.interface import AllostericSolver, SolverOutput
from allostery.registry import get_solver_registry, total_active_solvers
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

# ---------------------------------------------------------------------------
# Offline registry & metadata contract tests
# ---------------------------------------------------------------------------


def test_hybrid_registry_and_metadata_contracts() -> None:
    expected_baseline_hybrids = {
        "essa_fpocket",
        "apop",
        "allopred",
        "deeppocket",
        "mef_allosite",
        "deepallo",
        "ifsite",
    }
    assert expected_baseline_hybrids <= set(HYBRID_ACTIVE_SOLVERS)
    assert {"mef_allosite", "deepallo"} <= set(HYBRID_HCMD_SOLVERS)
    assert "ifsite" in HYBRID_HMD_SOLVERS
    assert tuple(HYBRID_SOLVER_REGISTRY) == HYBRID_ACTIVE_SOLVERS
    assert "bio3d_nma_cna" not in CLASSICAL_SOLVER_REGISTRY
    assert "bio3d_nma_cna" not in HYBRID_SOLVER_REGISTRY
    assert "encom_nrgten" not in CLASSICAL_SOLVER_REGISTRY
    assert total_active_solvers() == len(get_solver_registry())

    # MEF-AlloSite worker injects deterministic_fpocket_volume (default_rng, zero RandomState drift)
    ast.parse(learned_hybrid._MEF_ALLOSITE_WORKER_SCRIPT)
    assert "RandomState" not in learned_hybrid._MEF_ALLOSITE_WORKER_SCRIPT
    assert "def deterministic_fpocket_volume(" in learned_hybrid._MEF_ALLOSITE_WORKER_SCRIPT

    ap = AlloPredSolver()
    dp = DeepPocketSolver()
    mef = MEFAlloSiteSolver()
    da = DeepAlloSolver()
    ifs = IFSiteSolver()

    for solver, expected_subtype in (
        (ap, "H-CM"),
        (dp, "H-CD"),
        (mef, "H-CMD"),
        (da, "H-CMD"),
        (ifs, "H-MD"),
    ):
        assert isinstance(solver, AllostericSolver)
        assert solver.metadata.paradigm == "hybrid_prior"
        assert solver.metadata.taxonomy_group == "hybrid"
        assert solver.metadata.hybrid_subtype == expected_subtype
        assert solver.metadata.hardware_tier == "classical_cpu_gpu"
        assert solver.metadata.track == "B"
        assert solver.metadata.uses_custom_graph is True
        assert solver.metadata.uses_external_ml is True
        assert solver.metadata.r3_policy == "unsupported"

    assert ap.metadata.solver_name == "allopred"
    assert ap.metadata.family == "physics_ml_hybrid"
    assert ap.metadata.uses_orthosteric_seed is True
    assert ap.metadata.training_source == "Crystal_Holo_ASD"
    assert ap.metadata.leakage_clean_targets is not None
    assert "raw_native_se3_drift_by_ref" in ap.metadata.hyperparameters
    assert "raw_native_se3_drift" not in ap.metadata.hyperparameters

    assert dp.metadata.solver_name == "deeppocket"
    assert dp.metadata.uses_orthosteric_seed is False
    assert dp.metadata.uses_se3_canonicalization is True
    assert dp.metadata.raw_native_se3_drift == pytest.approx(0.073980)
    assert "raw_native_se3_drift_ref" in dp.metadata.hyperparameters
    assert dp.metadata.hyperparameters["fpocket_version"] == "4.2.3"
    assert "4.2.5" not in dp.metadata.hyperparameters["tool"]
    assert dp.metadata.hyperparameters["molgrid_version"] == "0.5.5"
    assert dp._timeout_sec is None

    assert mef.metadata.solver_name == "mef_allosite"
    assert mef.metadata.uses_orthosteric_seed is False
    assert mef.metadata.uses_se3_canonicalization is True
    assert mef.metadata.raw_native_se3_drift == pytest.approx(0.102290)
    assert "raw_native_se3_drift_ref" in mef.metadata.hyperparameters
    assert mef.metadata.hyperparameters["n_ensemble_models"] == 12
    assert "empirical_hcmd_audit" in mef.metadata.hyperparameters
    assert "mathfeature_diagnostics_note" in mef.metadata.hyperparameters
    assert mef._timeout_sec is None

    assert da.metadata.solver_name == "deepallo"
    assert da.metadata.family == "learned_hybrid"
    assert da.metadata.uses_orthosteric_seed is False
    assert da.metadata.training_source == "ASD_Release_201909_ProtBert_BFD_AutoGluon"
    assert "training_source_discrepancy_note" in da.metadata.hyperparameters
    assert "btaf294" in da.metadata.hyperparameters["citation"]
    assert da.metadata.leakage_clean_targets is not None

    assert ifs.metadata.solver_name == "ifsite"
    assert ifs.metadata.family == "learned_hybrid"
    assert ifs.metadata.uses_orthosteric_seed is False
    assert ifs.metadata.training_source == "Inverse_Folding_ESM_IF1_BindingMOAD_LightGBM"
    assert "s13321-024-00821-4" in ifs.metadata.hyperparameters["citation"]
    assert "multi_chain_continuous_adaptation" in ifs.metadata.hyperparameters
    assert ifs.metadata.leakage_clean_targets is not None


def test_deeppocket_and_mef_allosite_r3_and_offline_parsers(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    r3_struct, r3_graph = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R3, chain_id="A")
    with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2"):
        DeepPocketSolver().solve(r3_struct, r3_graph, [])
    with pytest.raises(RuntimeError, match=r"Tier R3|R1/R2"):
        MEFAlloSiteSolver().solve(r3_struct, r3_graph, [])

    r1_struct, _ = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R1, chain_id="A")
    rmap = write_sequential_cleaned_pdb(r1_struct, tmp_path / "syn.pdb")

    dp_payload = {
        "n_pockets": 2,
        "pockets": [
            {
                "rank": 1,
                "pocket_id": 2,
                "probability": 0.85,
                "segmented_residues": [["A", 1], ["A", 2]],
                "fpocket_residues": [["A", 1]],
            },
            {
                "rank": 2,
                "pocket_id": 1,
                "probability": 0.30,
                "segmented_residues": [],
                "fpocket_residues": [["A", 2], ["A", 5]],
            },
        ],
    }
    dp_scores = parse_deeppocket_payload(dp_payload, rmap, len(r1_struct.residues))
    assert np.all(np.isfinite(dp_scores))
    assert dp_scores[rmap[0]["idx"]] == pytest.approx(0.85)
    assert dp_scores[rmap[1]["idx"]] == pytest.approx(0.85)  # max across pockets
    assert dp_scores[rmap[4]["idx"]] == pytest.approx(0.30)  # fallback to fpocket_residues
    assert dp_scores[rmap[3]["idx"]] == pytest.approx(0.0)

    mef_payload = {
        "n_pockets": 2,
        "pockets": [
            {"pocket_id": 1, "probability": 0.72, "residues": [["A", 3], ["A", 4]]},
            {"pocket_id": 2, "probability": 0.25, "residues": [["A", 4], ["A", 6]]},
        ],
    }
    mef_scores = parse_mef_allosite_payload(mef_payload, rmap, len(r1_struct.residues))
    assert np.all(np.isfinite(mef_scores))
    assert mef_scores[rmap[2]["idx"]] == pytest.approx(0.72)
    assert mef_scores[rmap[3]["idx"]] == pytest.approx(0.72)
    assert mef_scores[rmap[5]["idx"]] == pytest.approx(0.25)
    assert mef_scores[rmap[0]["idx"]] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Offline unit tests: AlloPred, DeepAllo, IFSite
# ---------------------------------------------------------------------------


def test_allopred_r3_rejection_empty_seed_and_mapping(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    r3_struct, r3_graph = make_synthetic_structure(n_residues=8, tier=ResolutionTier.R3, chain_id="A")
    with pytest.raises(RuntimeError, match="Tier R3"):
        AlloPredSolver().solve(r3_struct, r3_graph, ["A:10"])

    r1_struct, r1_graph = make_synthetic_structure(n_residues=8, tier=ResolutionTier.R1, chain_id="A")
    out = AlloPredSolver().solve(r1_struct, r1_graph, [])
    validated = SolverOutput.model_validate(out)
    assert validated.residue_scores == [0.0] * 8

    pos = map_allopred_pocket_scores([0.95, 0.40], [[0, 1], [1, 2]], 5)
    assert pos[0] == pytest.approx(0.95)
    assert pos[1] == pytest.approx(0.95)
    assert pos[2] == pytest.approx(0.40)
    assert pos[3] == pytest.approx(0.0)
    assert pos[4] == pytest.approx(0.0)

    neg = map_allopred_pocket_scores([0.20, -0.50], [[0], [2]], 4)
    assert neg[0] == pytest.approx(0.20)
    assert neg[2] == pytest.approx(-0.50)
    assert neg[1] < neg[2]
    assert neg[3] < neg[2]

    empty = map_allopred_pocket_scores([], [], 4)
    assert np.allclose(empty, 0.0)
    with pytest.raises(ValueError, match="must match"):
        map_allopred_pocket_scores([0.5], [[0], [1]], 4)


def test_allopred_driver_parallel_spawn_safety_and_env_forwarding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """Verify _ALLOPRED_DRIVER_SCRIPT is spawn-safe valid Python and solve() forwards ALLOPRED_WORKERS + BLAS pins."""
    import ast
    import subprocess

    from allostery.hybrid import learned_hybrid as lh

    tree = ast.parse(lh._ALLOPRED_DRIVER_SCRIPT)
    top_func_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "_init_pocket_worker" in top_func_names
    assert "_eval_single_pocket" in top_func_names
    assert "main" in top_func_names
    assert 'if __name__ == "__main__":' in lh._ALLOPRED_DRIVER_SCRIPT
    assert "ProcessPoolExecutor" in lh._ALLOPRED_DRIVER_SCRIPT
    assert "ALLOPRED_WORKERS" in lh._ALLOPRED_DRIVER_SCRIPT
    for thr_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        assert thr_var in lh._ALLOPRED_DRIVER_SCRIPT

    # Verify AlloPredSolver.solve() forwards ALLOPRED_WORKERS and BLAS thread pins in subprocess env
    fake_fpocket = tmp_path / "fpocket"
    fake_svm = tmp_path / "svm_classify"
    fake_repo = tmp_path / "allopred_repo"
    fake_py = tmp_path / "python"
    fake_fpocket.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_svm.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_repo.mkdir()
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv("ALLOPRED_WORKERS", "4")
    captured_driver_env: dict[str, str] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if Path(cmd[0]) == fake_py:
            env = kwargs.get("env") or {}
            captured_driver_env.update({str(k): str(v) for k, v in env.items()})
            out_json = Path(cmd[6])
            out_json.write_text(
                json.dumps({"pocket_svm_scores": [0.42], "pocket_residue_triples": [[["A", 1, ""]]]}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(_shared.subprocess, "run", _fake_run)
    monkeypatch.setattr(lh.subprocess, "run", _fake_run)
    r1_struct, r1_graph = make_synthetic_structure(n_residues=8, tier=ResolutionTier.R1, chain_id="A", with_icodes=True)
    solver = AlloPredSolver(
        fpocket_bin=fake_fpocket,
        svm_classify_bin=fake_svm,
        allopred_repo=fake_repo,
        python_bin=fake_py,
    )
    ortho_key = r1_struct.residues[1].key  # insertion-code residue (A:100A)
    out = solver.solve(r1_struct, r1_graph, [ortho_key], seed=42)
    assert len(out.residue_scores) == 8
    assert max(out.residue_scores) == pytest.approx(0.42)
    assert captured_driver_env.get("ALLOPRED_WORKERS") == "4"
    assert captured_driver_env.get("OMP_NUM_THREADS") == "1"
    assert captured_driver_env.get("OPENBLAS_NUM_THREADS") == "1"
    assert captured_driver_env.get("MKL_NUM_THREADS") == "1"
    assert captured_driver_env.get("VECLIB_MAXIMUM_THREADS") == "1"


def test_deepallo_helpers_and_r3_rejection(
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    sample_info = (
        "Pocket 1 :\n"
        "\tScore : \t0.222\n"
        "\tDruggability Score : \t0.221\n"
        "\tNumber of Alpha Spheres : \t68\n"
        "\tTotal SASA : \t180.5\n"
        "\tPolar SASA : \t90.1\n"
        "\tApolar SASA : \t90.4\n"
        "\tVolume : \t684.7\n"
        "\tMean local hydrophobic density : \t22.5\n"
        "\tMean alpha sphere radius : \t3.9\n"
        "\tMean alp. sph. solvent access : \t0.45\n"
        "\tApolar alpha sphere proportion : \t0.51\n"
        "\tHydrophobicity score: \t12.3\n"
        "\tVolume score: \t3.4\n"
        "\tPolarity score: \t8\n"
        "\tCharge score : \t1\n"
        "\tProportion of polar atoms: \t40.0\n"
        "\tAlpha sphere density : \t6.1\n"
        "\tCent. of mass - Alpha Sphere max dist: \t14.2\n"
        "\tFlexibility : \t0.0\n"
        "\n"
    )
    feats = parse_fpocket_19_features(sample_info)
    assert len(feats) == 1 and len(feats[0]) == 19
    assert feats[0][0] == pytest.approx(0.222)
    assert feats[0][6] == pytest.approx(684.7)

    pocket_pdb = (
        "ATOM      1  N   SER A   5      10.000   2.000  -1.000  1.00  0.00           N  \n"
        "ATOM      2  CA  SER A   5      11.000   2.000  -1.000  1.00  0.00           C  \n"
        "ATOM      3  CA  ALA B  10       0.000   0.000   0.000  1.00  0.00           C  \n"
    )
    lookup = {("A", 5, ""): 2, ("B", 10, ""): 0}
    assert parse_fpocket_pocket_residues(pocket_pdb, lookup) == [0, 2]

    scores = project_pocket_scores_to_residues(6, [0.15, 0.72, float("nan")], [[0, 2], [2, 3], [4]])
    assert scores.tolist() == pytest.approx([0.15, 0.0, 0.72, 0.72, 0.0, 0.0])

    pqr_a = (
        "ATOM      1  STP STP     1       0.000   0.000   0.000  0.00  4.60\n"
        "ATOM      2  STP STP     1       2.000   0.000   0.000  0.00  4.60\n"
    )
    pqr_b = (
        "ATOM      2  STP STP     1       2.000   0.000   0.000  0.00  4.60\n"
        "ATOM      1  STP STP     1       0.000   0.000   0.000  0.00  4.60\n"
    )
    vol_a = deterministic_fpocket_volume(pqr_a, n_samples=10_000, seed=42)
    vol_b = deterministic_fpocket_volume(pqr_b, n_samples=10_000, seed=42)
    assert vol_a == vol_b and vol_a > 100.0
    assert deterministic_fpocket_volume("") == 0.0

    s_r3, g_r3 = make_two_chain_structure(r3_ca_only=True)
    with pytest.raises(RuntimeError, match="R3"):
        DeepAlloSolver().solve(s_r3, g_r3, [], seed=42)


def test_ifsite_backbone_coords_and_r3_rejection(
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    s_r1, _ = make_two_chain_structure(r3_ca_only=False)
    chains_r1 = build_backbone_coords_per_chain(s_r1)
    assert len(chains_r1) == 2
    assert all(c["n_missing_nc"] == 0 for c in chains_r1)
    assert np.asarray(chains_r1[0]["coords"]).shape == (4, 3, 3)

    s_r3, g_r3 = make_two_chain_structure(r3_ca_only=True)
    with pytest.raises(RuntimeError, match="R3"):
        IFSiteSolver().solve(s_r3, g_r3, [], seed=42)


def test_ifsite_r1_missing_terminal_n_native_nan_masking(
    monkeypatch: pytest.MonkeyPatch,
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """Regression test: R1 structures with 1-2 missing terminal N atoms use native NaN masking."""
    from dataclasses import replace

    from allostery.hybrid import learned_hybrid as lh

    s_r1, g_r1 = make_two_chain_structure(r3_ca_only=False)
    first_by_chain: dict[str, tuple[int, int]] = {}
    for idx, res in enumerate(s_r1.residues):
        cur = first_by_chain.get(res.chain)
        if cur is None or res.auth_seq_id < cur[0]:
            first_by_chain[res.chain] = (res.auth_seq_id, idx)
    modified_heavy = [list(atoms) for atoms in s_r1.heavy_atoms_by_idx]
    for _seq, idx in first_by_chain.values():
        modified_heavy[idx] = [(an, el, xyz) for an, el, xyz in modified_heavy[idx] if an != "N"]
    s_partial = replace(s_r1, heavy_atoms_by_idx=modified_heavy)

    chains = build_backbone_coords_per_chain(s_partial)
    assert len(chains) == 2
    for ch in chains:
        assert ch["n_missing_nc"] == 1
        assert ch["n_complete_backbone"] == len(ch["orig_indices"]) - 1
        arr = np.asarray(ch["coords"], dtype=np.float32)
        assert np.all(np.isnan(arr[0, 0, :]))
        assert np.all(np.isfinite(arr[0, 1:, :]))
        assert np.all(np.isfinite(arr[1:, :, :]))

    captured_payload: dict[str, Any] = {}

    def _fake_worker(
        python_exe: Path,
        script_source: str,
        payload: dict[str, Any],
        *,
        extra_env: dict[str, str] | None = None,
        timeout: float | None = None,
        prefix: str = "learned_worker_",
    ) -> dict[str, Any]:
        del python_exe, script_source, extra_env, timeout, prefix
        captured_payload.update(payload)
        return {"chain_probs": [[0.1 + 0.1 * i for i in range(len(ch["coords"]))] for ch in payload["chains"]]}

    monkeypatch.setattr(lh, "run_python_worker", _fake_worker)
    out = IFSiteSolver().solve(s_partial, g_r1, [], seed=42)
    assert len(out.residue_scores) == len(s_partial.residues)
    assert np.all(np.isfinite(out.residue_scores))
    sent_arr = np.asarray(captured_payload["chains"][0]["coords"], dtype=np.float32)
    assert np.all(np.isnan(sent_arr[0, 0, :]))
    assert np.all(np.isfinite(sent_arr[1:, :, :]))


@pytest.mark.parametrize(
    ("solver_kind", "expected_prefix"),
    [
        ("deeppocket", "evalpipe-deeppocket-"),
        ("mef_allosite", "evalpipe-mef-allosite-"),
    ],
)
def test_docker_hybrid_solvers_named_container_and_cleanup_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    solver_kind: str,
    expected_prefix: str,
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """Verify DeepPocket & MEF-AlloSite pass --name evalpipe-<solver>-<uuid> and run docker rm -f on timeout/interrupt."""
    import shutil
    import subprocess

    # Force absence of native Linux env so Docker fallback is exercised
    empty_tools = tmp_path / "empty_tools"
    empty_tools.mkdir()
    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(empty_tools))
    monkeypatch.setenv("ALLOSTERY_REMOTE_ROOT", str(empty_tools))
    monkeypatch.delenv("DEEPPOCKET_PYTHON", raising=False)
    monkeypatch.delenv("MEF_ALLOSITE_PYTHON", raising=False)

    s_r1, g_r1 = make_two_chain_structure(r3_ca_only=False)
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    if solver_kind == "deeppocket":
        (ckpt_dir / "first_model_fold1_best_test_auc_85001.pth.tar").write_bytes(b"ckpt")
        (ckpt_dir / "seg0_best_test_IOU_91.pth.tar").write_bytes(b"ckpt")
        solver: AllostericSolver = DeepPocketSolver(repo_dir=repo_dir, checkpoints_dir=ckpt_dir)
    else:
        (repo_dir / "AutogluonModels").mkdir()
        mf_dir = tmp_path / "mf"
        (mf_dir / "methods").mkdir(parents=True)
        (mf_dir / "methods" / "Kgap.py").write_text("# stub\n", encoding="utf-8")
        solver = MEFAlloSiteSolver(repo_dir=repo_dir, mathfeature_dir=mf_dir)

    assert solver.metadata.hyperparameters["execution_backend"] == "docker_fallback"

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)

    recorded_cmds: list[list[str]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "run":
            assert kwargs.get("start_new_session") is True
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=10.0)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(_shared.subprocess, "run", _fake_subprocess_run)

    with pytest.raises(subprocess.TimeoutExpired):
        solver.solve(s_r1, g_r1, [], seed=42)

    assert len(recorded_cmds) == 2
    run_cmd, rm_cmd = recorded_cmds
    assert run_cmd[:3] == ["/usr/bin/docker", "run", "--rm"]
    assert "--name" in run_cmd
    cname = run_cmd[run_cmd.index("--name") + 1]
    assert cname.startswith(expected_prefix)
    assert len(cname) > len(expected_prefix)
    assert rm_cmd == ["/usr/bin/docker", "rm", "-f", cname]


def test_deeppocket_native_linux_routing_zero_docker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """Verify DeepPocket executes 100% natively (ZERO Docker) when envs/deeppocket exists."""
    import subprocess

    from allostery.hybrid import learned_hybrid as lh

    tools = tmp_path / "tools_root"
    native_py = tools / "envs" / "deeppocket" / "bin" / "python"
    native_py.parent.mkdir(parents=True)
    native_py.write_text("#!/bin/sh\n", encoding="utf-8")
    ob_dir = tools / "envs" / "deeppocket" / "share" / "openbabel" / "3.1.1"
    ob_dir.mkdir(parents=True)
    (tools / "repos" / "DeepPocket").mkdir(parents=True)
    ckpt_dir = tools / "checkpoints" / "deeppocket"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "first_model_fold1_best_test_auc_85001.pth.tar").write_bytes(b"ckpt")
    (ckpt_dir / "seg0_best_test_IOU_91.pth.tar").write_bytes(b"ckpt")

    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(tools))
    monkeypatch.setenv("ALLOSTERY_REMOTE_ROOT", str(tools))
    monkeypatch.delenv("DEEPPOCKET_PYTHON", raising=False)

    def _forbid_docker(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Docker must NEVER be called when native deeppocket env exists!")

    captured: dict[str, Any] = {}

    def _fake_native_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = list(cmd)
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = dict(kwargs.get("env") or {})
        out_json = Path(cmd[-1])
        out_json.write_text(
            json.dumps(
                {
                    "n_pockets": 1,
                    "pockets": [
                        {
                            "rank": 1,
                            "pocket_id": 1,
                            "probability": 0.91,
                            "segmented_residues": [["A", 1], ["A", 2]],
                            "fpocket_residues": [["A", 1]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lh, "run_docker_worker", _forbid_docker)
    monkeypatch.setattr(lh.subprocess, "run", _fake_native_run)

    s_r1, g_r1 = make_two_chain_structure(r3_ca_only=False)
    solver = DeepPocketSolver()
    assert solver.metadata.hyperparameters["execution_backend"] == "native_linux"
    out = solver.solve(s_r1, g_r1, [], seed=42)
    assert max(out.residue_scores) == pytest.approx(0.91)
    assert Path(captured["cmd"][0]) == native_py
    assert captured["env"]["PATH"].startswith(str(native_py.parent))
    assert captured["env"]["BABEL_DATADIR"] == str(ob_dir)
    assert captured["env"]["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"
    assert captured["env"]["WANDB_MODE"] == "disabled"
    assert captured["cwd"] == str(Path(captured["cmd"][-1]).parent)


def test_mef_allosite_native_linux_routing_and_mathfeature_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    make_two_chain_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    """Verify MEF-AlloSite runs 100% natively (ZERO Docker) and fails fast if MathFeature is missing."""
    import ast
    import subprocess

    from allostery.hybrid import learned_hybrid as lh

    # Worker script must parse cleanly, run Kgap.py with check=True, and emit diagnostics
    ast.parse(lh._MEF_ALLOSITE_WORKER_SCRIPT)
    assert "check=True" in lh._MEF_ALLOSITE_WORKER_SCRIPT
    assert '"n_selected_features_from_kgap"' in lh._MEF_ALLOSITE_WORKER_SCRIPT
    assert '"n_nan_feature_cells_per_subset"' in lh._MEF_ALLOSITE_WORKER_SCRIPT

    tools = tmp_path / "tools_root"
    native_py = tools / "envs" / "mef_allosite" / "bin" / "python"
    native_py.parent.mkdir(parents=True)
    native_py.write_text("#!/bin/sh\n", encoding="utf-8")
    (tools / "tools" / "MEF-AlloSite" / "AutogluonModels").mkdir(parents=True)
    mf_dir = tools / "tools" / "MathFeature"
    mf_dir.mkdir(parents=True)

    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(tools))
    monkeypatch.setenv("ALLOSTERY_REMOTE_ROOT", str(tools))
    monkeypatch.delenv("MEF_ALLOSITE_PYTHON", raising=False)

    s_r1, g_r1 = make_two_chain_structure(r3_ca_only=False)
    # Missing Kgap.py MUST fail fast (refuse silent skip)
    with pytest.raises(FileNotFoundError, match=r"Kgap\.py"):
        MEFAlloSiteSolver().solve(s_r1, g_r1, [], seed=42)

    # Provision Kgap.py and verify 100% native Linux routing with ZERO Docker
    (mf_dir / "methods").mkdir(parents=True)
    (mf_dir / "methods" / "Kgap.py").write_text("# stub\n", encoding="utf-8")

    def _forbid_docker(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Docker must NEVER be called when native mef_allosite env exists!")

    captured: dict[str, Any] = {}

    def _fake_native_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = list(cmd)
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = dict(kwargs.get("env") or {})
        out_json = Path(cmd[-1])
        out_json.write_text(
            json.dumps(
                {
                    "n_pockets": 1,
                    "pockets": [{"pocket_id": 1, "probability": 0.83, "residues": [["A", 1]]}],
                    "diagnostics": {
                        "mathfeature_present": True,
                        "kgap_returncode": 0,
                        "n_merged_cols": 9461,
                        "n_unique_selected_features": 36,
                        "n_selected_features_from_kgap": 0,
                        "n_nan_feature_cells_per_subset": {},
                        "n_models_loaded": 12,
                    },
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lh, "run_docker_worker", _forbid_docker)
    monkeypatch.setattr(lh.subprocess, "run", _fake_native_run)

    solver = MEFAlloSiteSolver()
    assert solver.metadata.hybrid_subtype == "H-CMD"
    assert solver.metadata.hyperparameters["execution_backend"] == "native_linux"
    out = solver.solve(s_r1, g_r1, [], seed=42)
    assert max(out.residue_scores) == pytest.approx(0.83)
    assert Path(captured["cmd"][0]) == native_py
    assert captured["env"]["PATH"].startswith(str(native_py.parent))
    assert captured["cwd"] == str(Path(captured["cmd"][-1]).parent)


@pytest.mark.requires_structures
def test_real_allopred_on_tier1_sample_and_se3_invariance(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
) -> None:
    if not ml_tool_path("envs/biophys/bin/fpocket").exists() or not ml_tool_path("bin/svm_classify").exists():
        pytest.skip("Local .tools/ AlloPred binaries not provisioned")

    struct, graph, ortho_keys = reference_structure_r1
    canon_solver = AlloPredSolver(canonicalize_se3=True)
    raw_solver = AlloPredSolver(canonicalize_se3=False)
    out = SolverOutput.model_validate(canon_solver.solve(struct, graph, ortho_keys, seed=42))
    arr = np.asarray(out.residue_scores, dtype=np.float64)
    assert arr.shape == (len(struct.residues),)
    assert np.all(np.isfinite(arr))
    assert float(np.max(arr)) > float(np.min(arr))

    drift = measure_raw_vs_canonical_se3_drift(
        lambda s: raw_solver.solve(s, graph, ortho_keys, seed=42),
        lambda s: canon_solver.solve(s, graph, ortho_keys, seed=42),
        struct,
        seed=42,
    )
    assert drift["canonical_passed"] is True
    assert drift["canonicalized_se3_drift"] <= 1e-6


@pytest.mark.requires_structures
def test_real_ifsite_layer_b_invariance_and_r3(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    assert_se3_invariance: Callable[..., np.ndarray],
) -> None:
    if not ml_env_python("ml_torch").exists() or not ml_tool_path("repos/binding-sites/models").exists():
        pytest.skip("IFSite toolchain not installed in .tools/")
    struct, graph, _ortho = reference_structure_r1
    solver = IFSiteSolver()
    orig = assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0 and float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(s_r3, g_r3, [], seed=42)


@pytest.mark.requires_structures
def test_real_deepallo_layer_b_invariance_and_r3(
    reference_structure_r1: tuple[CleanedStructure, GraphBundle, list[str]],
    assert_se3_invariance: Callable[..., np.ndarray],
) -> None:
    if not ml_env_python("ml_deepallo").exists() or not ml_tool_path("models/deepallo/automl").exists():
        pytest.skip("DeepAllo toolchain not installed in .tools/")
    struct, graph, _ortho = reference_structure_r1
    solver = DeepAlloSolver()
    orig = assert_se3_invariance(solver, struct, graph)
    assert float(np.min(orig)) >= 0.0 and float(np.max(orig)) <= 1.0

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    with pytest.raises(RuntimeError, match="R3"):
        solver.solve(s_r3, g_r3, [], seed=42)
