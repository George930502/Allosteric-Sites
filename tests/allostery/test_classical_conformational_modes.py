"""Unit and integration tests for allostery.classical.conformational_modes (COVIB)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery.classical._shared import (
    biophys_python_path,
    degrade_structure_to_r3,
    resolve_tool,
)
from allostery.classical.conformational_modes import (
    COVIBOpenSolver,
    COVIBPaperFaithfulSolver,
)
from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph, load_and_clean_structure
from evalpipe.models import ResidueInfo, ResolutionTier

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_structure(
    n_residues: int = 12,
    *,
    tier: ResolutionTier = ResolutionTier.R1,
    chain_id: str = "AAA",
) -> tuple[CleanedStructure, GraphBundle]:
    """Build a deterministic synthetic helical protein structure + GraphBundle."""
    residues: list[ResidueInfo] = []
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    ca_list: list[np.ndarray] = []
    cb_list: list[np.ndarray] = []

    comps = ["ALA", "LEU", "VAL", "PHE", "GLU", "LYS", "ASP", "ARG", "SER", "THR", "TYR", "TRP"]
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


def _se3_permute(
    structure: CleanedStructure,
    graph: GraphBundle,
    *,
    seed: int = 123,
) -> tuple[CleanedStructure, GraphBundle, np.ndarray]:
    """Apply a random proper SO(3) rotation + translation + residue permutation."""
    n = len(structure.residues)
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    trans = np.array([15.2, -9.8, 22.4], dtype=np.float64)
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)

    def _xf(pt: np.ndarray) -> np.ndarray:
        return pt @ q.T + trans

    new_res = []
    for old_i in perm:
        r = structure.residues[int(old_i)]
        ca_n = _xf(np.asarray(r.ca_xyz, dtype=np.float64))
        cb_n = _xf(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
        new_res.append(
            r.model_copy(
                update={
                    "ca_xyz": (float(ca_n[0]), float(ca_n[1]), float(ca_n[2])),
                    "cb_or_centroid_xyz": (float(cb_n[0]), float(cb_n[1]), float(cb_n[2])),
                }
            )
        )
    new_heavy = [
        [(a, el, _xf(xyz)) for a, el, xyz in structure.heavy_atoms_by_idx[int(old_i)]]
        for old_i in perm
    ]
    new_struct = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path=structure.cif_path,
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=new_res,
        ca_coords=_xf(structure.ca_coords[perm]),
        cb_coords=_xf(structure.cb_coords[perm]),
        rsasa_array=structure.rsasa_array[perm].copy(),
        ca_neighbors_10a_array=structure.ca_neighbors_10a_array[perm].copy(),
        z_b_array=structure.z_b_array[perm].copy(),
        ca_dmat=structure.ca_dmat[np.ix_(perm, perm)].copy(),
        key_to_idx={r.key: idx for idx, r in enumerate(new_res)},
        heavy_atoms_by_idx=new_heavy,
    )
    new_graph = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=graph.n_residues,
        beta=graph.beta,
        backbone_mask=graph.backbone_mask[np.ix_(perm, perm)].copy(),
        noncovalent_mask=graph.noncovalent_mask[np.ix_(perm, perm)].copy(),
        eps_matrix=graph.eps_matrix[np.ix_(perm, perm)].copy(),
        weight_matrix=graph.weight_matrix[np.ix_(perm, perm)].copy(),
        heavy_atom_edge_count=graph.heavy_atom_edge_count,
        edge_class_counts=dict(graph.edge_class_counts),
    )
    return new_struct, new_graph, inv_perm


# ---------------------------------------------------------------------------
# Structure-free unit tests
# ---------------------------------------------------------------------------


def test_covib_protocol_and_metadata_compliance() -> None:
    solver = COVIBPaperFaithfulSolver(cache_dir=None)
    assert COVIBOpenSolver is COVIBPaperFaithfulSolver
    assert isinstance(solver, AllostericSolver)
    covib_meta = solver.metadata
    assert covib_meta.solver_name == "covib_allatom_zigzag_fpocket"
    assert covib_meta.paradigm == "classical_physics"
    assert covib_meta.track == "B"
    assert covib_meta.uses_custom_graph is True
    assert covib_meta.uses_external_ml is False
    assert covib_meta.uses_orthosteric_seed is False
    assert covib_meta.hyperparameters["uses_force_field"] is True
    assert "OpenMM_amber14all_OBC2_GB_Lanczos_HVP" in covib_meta.hyperparameters["pipeline_provenance"]
    assert "AmberTools25_LMOD" not in covib_meta.hyperparameters["pipeline_provenance"]
    assert "HEADER 0" in covib_meta.hyperparameters["fpocket_score_field"]


def test_covib_r3_native_fallback_and_invariance() -> None:
    struct, graph = _make_synthetic_structure(n_residues=14, tier=ResolutionTier.R3)
    xform_struct, xform_graph, inv_perm = _se3_permute(struct, graph, seed=99)

    solver = COVIBPaperFaithfulSolver(n_conformers=12, n_modes=6, cache_dir=None)
    out1 = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10", "AAA:11"], seed=42))
    out2 = SolverOutput.model_validate(solver.solve(xform_struct, xform_graph, ["AAA:10", "AAA:11"], seed=42))
    s1 = np.asarray(out1.residue_scores, dtype=np.float64)
    s2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
    assert np.max(np.abs(s1 - s2)) <= 1e-6


def test_covib_solver_mocked_subprocess_and_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    struct, graph = _make_synthetic_structure(n_residues=6, chain_id="AAA")
    calls = {"count": 0}

    def fake_run(cmd: list[str], cwd: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls["count"] += 1
        out_json = Path(cmd[-1])
        out_json.write_text(
            json.dumps({"scores": [0.1, 0.2, 0.8, 0.3, 0.0, 0.5]}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    cache_dir = tmp_path / "covib_cache"
    solver = COVIBPaperFaithfulSolver(
        n_conformers=10,
        cache_dir=cache_dir,
        python_bin=tmp_path / "python",
        fpocket_bin=tmp_path / "fpocket",
    )
    out1 = SolverOutput.model_validate(solver.solve(struct, graph, ["AAA:10"], seed=42))
    assert calls["count"] == 1
    assert out1.residue_scores == pytest.approx([0.1, 0.2, 0.8, 0.3, 0.0, 0.5])

    # Second call on SE(3)+permuted structure must hit cache with 0 subprocess calls and 0 drift
    xform_struct, xform_graph, inv_perm = _se3_permute(struct, graph, seed=55)
    out2 = SolverOutput.model_validate(solver.solve(xform_struct, xform_graph, ["AAA:10"], seed=42))
    assert calls["count"] == 1
    s2 = np.asarray(out2.residue_scores)[inv_perm]
    assert np.allclose(s2, out1.residue_scores)


# ---------------------------------------------------------------------------
# Real-tool integration test
# ---------------------------------------------------------------------------


def _covib_tools_available() -> bool:
    try:
        resolve_tool("fpocket")
        return biophys_python_path().exists()
    except FileNotFoundError:
        return False


@pytest.mark.requires_structures
@pytest.mark.skipif(not _covib_tools_available(), reason="Local .tools/ OpenMM/fpocket not installed")
def test_real_covib_on_tier1_4e43_with_invariance_and_r3(tmp_path: Path) -> None:
    from evalpipe.models import BenchmarkEntry
    from evalpipe.runner import _run_se3_permutation_invariance_check

    manifest = json.loads((REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8"))
    entry_dict = next(e for e in manifest["entries"] if e["apo_pdb"] == "4E43")
    entry = BenchmarkEntry.model_validate(entry_dict)
    struct = load_and_clean_structure(REPO_ROOT / entry.apo_cif_path, entry.apo_chains)
    graph = build_structural_graph(struct)

    solver = COVIBPaperFaithfulSolver(
        n_conformers=4,
        n_lanczos_modes=20,
        n_modes=8,
        n_zig_steps=2,
        min_iterations=10,
        cache_dir=tmp_path / "covib_cache",
    )
    out = SolverOutput.model_validate(solver.solve(struct, graph, entry.orthosteric_residues, seed=42))
    scores = np.asarray(out.residue_scores, dtype=np.float64)
    assert len(scores) == len(struct.residues)
    assert float(np.std(scores)) > 0.0
    inv = _run_se3_permutation_invariance_check(solver, struct, graph, entry, scores, seed=42)
    assert inv["passed"] is True, f"{solver.metadata.solver_name} failed invariance: {inv}"

    s_r3, g_r3 = degrade_structure_to_r3(struct)
    r3_solver = COVIBPaperFaithfulSolver(n_conformers=6, cache_dir=None)
    out_r3 = SolverOutput.model_validate(r3_solver.solve(s_r3, g_r3, entry.orthosteric_residues, seed=42))
    inv_r3 = _run_se3_permutation_invariance_check(
        r3_solver, s_r3, g_r3, entry, np.asarray(out_r3.residue_scores, dtype=np.float64), seed=42
    )
    assert inv_r3["passed"] is True, f"{r3_solver.metadata.solver_name} failed R3 invariance: {inv_r3}"
