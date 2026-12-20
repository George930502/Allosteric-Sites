"""Unit and integration tests for evalpipe.scaffold Track A/B/C generation and test-suite parity."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from evalpipe.runner import load_solver
from evalpipe.scaffold import scaffold_solver


def test_scaffold_solver_tracks_a_b_c_and_hybrid_validation(tmp_path: Path) -> None:
    sp_a, tp_a = scaffold_solver("alpha_enm", track="A", output_dir=tmp_path)
    assert sp_a.exists() and tp_a.exists()
    solver_a, _ = load_solver(f"{sp_a}:AlphaEnmSolver")
    assert solver_a.metadata.track == "A"
    assert solver_a.metadata.uses_custom_graph is False
    assert solver_a.metadata.taxonomy_group == "classical"
    assert solver_a.metadata.r3_policy == "native_ca"

    sp_b, tp_b = scaffold_solver(
        "beta_hybrid",
        track="B",
        paradigm="hybrid_prior",
        taxonomy_group="hybrid",
        hybrid_subtype="H-CM",
        uses_orthosteric_seed=False,
        output_dir=tmp_path,
    )
    assert sp_b.exists() and tp_b.exists()
    solver_b, _ = load_solver(f"{sp_b}:BetaHybridSolver")
    assert solver_b.metadata.track == "B"
    assert solver_b.metadata.uses_custom_graph is True
    assert solver_b.metadata.uses_orthosteric_seed is False
    assert solver_b.metadata.taxonomy_group == "hybrid"
    assert solver_b.metadata.hybrid_subtype == "H-CM"

    # Track C quantum scaffold emits honest zero-count placeholder hardware_provenance with explicit TODO
    # so generated tests pass out of the box without fabricating nonzero circuit gate counts.
    sp_c, tp_c = scaffold_solver(
        "gamma_qpu",
        track="C",
        paradigm="quantum",
        taxonomy_group="quantum",
        output_dir=tmp_path,
    )
    assert sp_c.exists() and tp_c.exists()
    solver_c, _ = load_solver(f"{sp_c}:GammaQpuSolver")
    assert solver_c.metadata.track == "C"
    assert solver_c.metadata.taxonomy_group == "quantum"
    assert solver_c.metadata.paradigm == "quantum"
    assert solver_c.metadata.uses_custom_graph is False
    assert solver_c.metadata.consumes_canonical_graph is True
    assert solver_c.metadata.quantum_execution_mode == "statevector"
    assert solver_c.metadata.hardware_tier == "5A_NISQ"
    prov_c = solver_c.metadata.hardware_provenance
    assert prov_c is not None
    assert prov_c["n_qubits"] == 1
    assert prov_c["n_1q_gates"] == 0
    assert prov_c["n_2q_gates"] == 0
    assert prov_c["depth_2q"] == 0
    assert prov_c["data_loading_2q_gates"] == 0
    assert prov_c["evolution_2q_gates"] == 0
    assert prov_c["opaque_multi_qubit_unitary"] is False
    assert prov_c["gate_basis"] == ["rz", "sx", "x", "cx"]
    assert "TODO" in str(prov_c.get("notes", ""))

    # Quantum-bearing hybrid subtype (H-CQ) also emits valid placeholder hardware_provenance out of the box
    sp_hcq, _ = scaffold_solver(
        "gamma_hcq",
        track="C",
        paradigm="hybrid_prior",
        taxonomy_group="hybrid",
        hybrid_subtype="H-CQ",
        uses_orthosteric_seed=False,
        output_dir=tmp_path,
    )
    solver_hcq, _ = load_solver(f"{sp_hcq}:GammaHcqSolver")
    assert solver_hcq.metadata.taxonomy_group == "hybrid"
    assert solver_hcq.metadata.hybrid_subtype == "H-CQ"
    assert solver_hcq.metadata.hardware_tier == "5A_NISQ"
    assert solver_hcq.metadata.quantum_execution_mode == "statevector"
    assert solver_hcq.metadata.hardware_provenance is not None
    assert solver_hcq.metadata.hardware_provenance["n_2q_gates"] == 0
    assert "TODO" in str(solver_hcq.metadata.hardware_provenance.get("notes", ""))

    # 3-way H-CMD hybrid sets uses_external_ml=True with training_source stub
    sp_cmd, _ = scaffold_solver(
        "delta_cmd",
        track="B",
        paradigm="hybrid_prior",
        taxonomy_group="hybrid",
        hybrid_subtype="H-CMD",
        output_dir=tmp_path,
    )
    solver_cmd, _ = load_solver(f"{sp_cmd}:DeltaCmdSolver")
    assert solver_cmd.metadata.hybrid_subtype == "H-CMD"
    assert solver_cmd.metadata.uses_external_ml is True
    assert solver_cmd.metadata.training_source is not None

    with pytest.raises(ValueError, match="track"):
        scaffold_solver("bad_track", track="Z", output_dir=tmp_path)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="hybrid_subtype"):
        scaffold_solver(
            "bad_hyb",
            track="B",
            taxonomy_group="classical",
            hybrid_subtype="H-CC",
            output_dir=tmp_path,
        )

    sp_default_hyb, _ = scaffold_solver("default_hyb", track="B", taxonomy_group="hybrid", output_dir=tmp_path)
    solver_default_hyb, _ = load_solver(f"{sp_default_hyb}:DefaultHybSolver")
    assert solver_default_hyb.metadata.paradigm == "hybrid_prior"
    assert solver_default_hyb.metadata.hybrid_subtype == "H-CC"

    # Explicit contradictory paradigm vs taxonomy_group must be rejected
    with pytest.raises(ValueError, match="Contradictory paradigm"):
        scaffold_solver(
            "bad_split",
            track="B",
            paradigm="classical_physics",
            taxonomy_group="quantum",
            output_dir=tmp_path,
        )


def test_scaffold_generated_test_suite_passes_from_arbitrary_cwd_with_invariance(tmp_path: Path) -> None:
    """Generated test_solver.py uses public evalpipe.testing, is CWD-independent, and passes pytest."""
    sp, tp = scaffold_solver("cwd_parity_demo", track="A", output_dir=tmp_path / "sub")
    test_text = tp.read_text(encoding="utf-8")
    assert "Path(__file__).resolve()" in test_text
    assert "from evalpipe.testing import" in test_text
    assert "assert_solver_contract" in test_text
    assert "assert_se3_permutation_invariance" in test_text
    assert "_align_solver_output" not in test_text

    # Execute pytest on the generated test file from an unrelated working directory
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(tp)],
        cwd=str(other_cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Generated test_solver.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert sp.exists()


def test_scaffold_rejects_trailing_newline_in_solver_name(tmp_path: Path) -> None:
    """scaffold_solver uses \\Z anchor so trailing newline names are rejected cleanly."""
    with pytest.raises(ValueError, match="Invalid solver name"):
        scaffold_solver("evil_name\n", output_dir=tmp_path)
    with pytest.raises(ValueError, match="Invalid solver name"):
        scaffold_solver("evil_name\r\n", output_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_scaffold_track_c_quantum_unseeded_generated_tests_pass_out_of_box(tmp_path: Path) -> None:
    """Quickstart `--track C --paradigm quantum --unseeded` scaffold passes pytest out of the box."""
    sp, tp = scaffold_solver(
        "my_qpu_method",
        track="C",
        paradigm="quantum",
        uses_orthosteric_seed=False,
        output_dir=tmp_path / "submissions",
    )
    assert sp.exists() and tp.exists()
    solver, _ = load_solver(f"{sp}:MyQpuMethodSolver")
    assert solver.metadata.track == "C"
    assert solver.metadata.taxonomy_group == "quantum"
    assert solver.metadata.uses_orthosteric_seed is False
    assert solver.metadata.hardware_tier == "5A_NISQ"
    assert solver.metadata.quantum_execution_mode == "statevector"
    assert solver.metadata.hardware_provenance is not None
    assert solver.metadata.hardware_provenance["n_1q_gates"] == 0
    assert solver.metadata.hardware_provenance["n_2q_gates"] == 0
    assert solver.metadata.hardware_provenance["depth_2q"] == 0
    assert solver.metadata.hardware_provenance["opaque_multi_qubit_unitary"] is False

    other_cwd = tmp_path / "run_cwd"
    other_cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-W", "error::RuntimeWarning", str(tp)],
        cwd=str(other_cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Generated quantum test_solver.py failed:\n{proc.stdout}\n{proc.stderr}"


def test_scaffold_coexists_with_template_under_pyproject_importlib(tmp_path: Path) -> None:
    """Scaffolding submissions/my_method alongside submissions/_template collects & passes with pyproject.toml."""
    repo_root = Path(__file__).resolve().parents[2]
    pyproject_path = repo_root / "pyproject.toml"
    assert "--import-mode=importlib" in pyproject_path.read_text(encoding="utf-8")

    subs_dir = tmp_path / "submissions"
    template_dst = subs_dir / "_template"
    template_dst.mkdir(parents=True)
    shutil.copy2(repo_root / "submissions" / "_template" / "solver.py", template_dst / "solver.py")
    shutil.copy2(repo_root / "submissions" / "_template" / "test_solver.py", template_dst / "test_solver.py")

    sp, tp = scaffold_solver("my_method", track="A", output_dir=subs_dir)
    assert sp.exists() and tp.exists()
    assert not (template_dst / "__init__.py").exists()
    assert not (subs_dir / "my_method" / "__init__.py").exists()

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(pyproject_path),
            "-W",
            "error::RuntimeWarning",
            str(subs_dir),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, f"Pytest failed across coexisting submission test_solver.py files:\n{combined}"
    assert "ImportPathMismatchError" not in combined
    assert "6 passed" in proc.stdout
