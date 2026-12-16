"""Unit and integration tests for evalpipe.scaffold Track A/B/C generation and test-suite parity."""

from __future__ import annotations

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

    sp_c, tp_c = scaffold_solver(
        "gamma_qpu",
        track="C",
        paradigm="hardware_nisq",
        taxonomy_group="hardware_nisq",
        output_dir=tmp_path,
    )
    assert sp_c.exists() and tp_c.exists()
    solver_c, _ = load_solver(f"{sp_c}:GammaQpuSolver")
    assert solver_c.metadata.track == "C"
    assert solver_c.metadata.taxonomy_group == "hardware_nisq"
    assert solver_c.metadata.paradigm == "hardware_nisq"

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
    assert solver_default_hyb.metadata.hybrid_subtype == "H-CC"


def test_scaffold_generated_test_suite_passes_from_arbitrary_cwd_with_invariance(tmp_path: Path) -> None:
    """Generated test_solver.py is CWD-independent, uses int32/beta=0.5/negative eps, and passes pytest."""
    sp, tp = scaffold_solver("cwd_parity_demo", track="A", output_dir=tmp_path / "sub")
    test_text = tp.read_text(encoding="utf-8")
    assert "Path(__file__).resolve()" in test_text
    assert "np.int32" in test_text
    assert "beta = 0.5" in test_text
    assert "-1.5" in test_text
    assert "se3" in test_text.lower() or "invariance" in test_text.lower()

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
