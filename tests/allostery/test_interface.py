"""Contract tests for src/allostery/interface.py and evalpipe import isolation."""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from allostery import AllostericSolver, SolverMetadata, SolverOutput

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_metadata(**overrides: Any) -> SolverMetadata:
    defaults: dict[str, Any] = {
        "solver_name": "dummy_enm",
        "family": "enm",
        "paradigm": "classical_physics",
        "track": "A",
        "uses_orthosteric_seed": True,
        "uses_external_ml": False,
        "hyperparameters": {"cutoff_A": 10.0},
    }
    defaults.update(overrides)
    return SolverMetadata(**defaults)


def test_solver_metadata_valid_and_defaults() -> None:
    meta = _make_metadata()
    assert meta.solver_name == "dummy_enm"
    assert meta.paradigm == "classical_physics"
    assert meta.track == "A"
    assert meta.version == "0.1.0"
    assert meta.hyperparameters == {"cutoff_A": 10.0}

    meta_minimal = SolverMetadata(
        solver_name="ctqw_v1",
        family="ctqw",
        paradigm="quantum_propagator",
        track="B",
        uses_orthosteric_seed=False,
        uses_external_ml=False,
    )
    assert meta_minimal.hyperparameters == {}
    assert meta_minimal.version == "0.1.0"


def test_solver_metadata_rejects_invalid_paradigm_or_track() -> None:
    with pytest.raises(ValidationError):
        _make_metadata(paradigm="invalid_paradigm")
    with pytest.raises(ValidationError):
        _make_metadata(track="Z")


def test_solver_output_valid_with_and_without_matrix() -> None:
    meta = _make_metadata()
    out_no_mat = SolverOutput(
        target_id="KRAS_G12C_official",
        residue_keys=["B:1", "B:2", "B:3"],
        residue_scores=[0.1, 0.5, 0.9],
        metadata=meta,
        runtime_sec=0.05,
    )
    assert out_no_mat.connectivity_matrix is None
    assert len(out_no_mat.residue_scores) == 3

    out_with_mat = SolverOutput(
        target_id="KRAS_G12C_official",
        residue_keys=["B:1", "B:2"],
        residue_scores=[0.2, 0.8],
        connectivity_matrix=[[1.0, 0.3], [0.3, 1.0]],
        metadata=meta,
    )
    assert out_with_mat.connectivity_matrix == [[1.0, 0.3], [0.3, 1.0]]
    assert out_with_mat.runtime_sec == 0.0


def test_solver_output_rejects_empty_and_length_mismatch() -> None:
    meta = _make_metadata()
    with pytest.raises(ValidationError, match="non-empty"):
        SolverOutput(
            target_id="T1",
            residue_keys=[],
            residue_scores=[],
            metadata=meta,
        )
    with pytest.raises(ValidationError, match="must match residue_keys length"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.5],
            metadata=meta,
        )


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_solver_output_rejects_nonfinite_scores_and_matrix(bad_val: float) -> None:
    meta = _make_metadata()
    with pytest.raises(ValidationError, match="finite"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.5, bad_val],
            metadata=meta,
        )
    with pytest.raises(ValidationError, match="non-finite"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.5, 0.6],
            connectivity_matrix=[[1.0, bad_val], [0.0, 1.0]],
            metadata=meta,
        )


def test_solver_output_rejects_matrix_shape_mismatch_and_negative_runtime() -> None:
    meta = _make_metadata()
    with pytest.raises(ValidationError, match="row count"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.1, 0.2],
            connectivity_matrix=[[1.0, 0.0]],
            metadata=meta,
        )
    with pytest.raises(ValidationError, match="row 1 length"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1", "A:2"],
            residue_scores=[0.1, 0.2],
            connectivity_matrix=[[1.0, 0.0], [0.0]],
            metadata=meta,
        )
    with pytest.raises(ValidationError, match="runtime_sec"):
        SolverOutput(
            target_id="T1",
            residue_keys=["A:1"],
            residue_scores=[0.1],
            metadata=meta,
            runtime_sec=-0.1,
        )


def test_dummy_allosteric_solver_protocol_compliance() -> None:
    class _DummySolver:
        def __init__(self) -> None:
            self.metadata = _make_metadata()

        def solve(
            self,
            structure: Any,
            graph: Any,
            orthosteric_keys: Sequence[str],
            *,
            seed: int = 42,
        ) -> SolverOutput:
            keys = ["A:10", "A:11"]
            return SolverOutput(
                target_id=f"dummy_{seed}",
                residue_keys=keys,
                residue_scores=[0.25, 0.75],
                connectivity_matrix=[[1.0, 0.2], [0.2, 1.0]],
                metadata=self.metadata,
                runtime_sec=0.001,
            )

    solver = _DummySolver()
    assert isinstance(solver, AllostericSolver)
    result = solver.solve(structure=None, graph=None, orthosteric_keys=["A:10"], seed=7)
    assert result.target_id == "dummy_7"
    assert result.residue_keys == ["A:10", "A:11"]


def test_evalpipe_has_zero_imports_from_allostery_or_submissions() -> None:
    """Architectural boundary lock: src/evalpipe/ must never import allostery or submissions."""
    evalpipe_dir = REPO_ROOT / "src" / "evalpipe"
    py_files = sorted(evalpipe_dir.rglob("*.py"))
    assert py_files, f"No Python files found in {evalpipe_dir}"

    forbidden = {"allostery", "submissions"}
    violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    if top_pkg in forbidden:
                        violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                if top_pkg in forbidden:
                    violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports from {node.module}")

    assert violations == [], f"Forbidden imports in src/evalpipe/: {violations}"
