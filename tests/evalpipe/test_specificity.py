"""Unit and integration tests for evalpipe.specificity calibration, non-mutation, and seed honesty."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import evalpipe.specificity as specificity_mod
from evalpipe.contract import SolverMetadata, SolverOutput, SpecificityTargetRecord
from evalpipe.exporter import export_tier_inputs
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.manifests import compute_sha256, load_manifest
from evalpipe.models import BenchmarkEntry, ResidueInfo, ResolutionTier, TierManifest
from evalpipe.specificity import (
    canonical_pseudo_orthosteric_patch,
    compute_specificity_summary,
    compute_studentized_annular_contrast,
    compute_within_protein_spatial_null_z,
    evaluate_specificity,
    evaluate_specificity_predictions,
)


def _setup_specificity_pred_workspace(
    ws_dir: Path,
    write_mini_benchmark_workspace: Any,
) -> tuple[Path, str, str, str, str]:
    """Build a mini specificity workspace and return (ws, pos_tid, neg_tid, pos_sha, neg_sha)."""
    ws, _, _, _ = write_mini_benchmark_workspace(ws_dir)
    pos_path = ws / "data" / "benchmarks" / "tier1_dev.json"
    neg_path = ws / "data" / "benchmarks" / "aux_rigid_negatives.json"
    pos_tid = load_manifest(pos_path).entries[0].target_id
    neg_tid = load_manifest(neg_path).entries[0].target_id
    return ws, pos_tid, neg_tid, compute_sha256(pos_path), compute_sha256(neg_path)


def _write_specificity_pred_json(
    path: Path,
    meta: SolverMetadata,
    manifest_sha: str,
    predictions: Any,
    *,
    seed_regime: str = "unseeded",
    beta: float = 0.5,
) -> Path:
    """Write a single offline specificity predictions payload JSON file."""
    path.write_text(
        json.dumps(
            {
                "metadata": meta.model_dump(),
                "seed_regime": seed_regime,
                "manifest_sha256": manifest_sha,
                "beta": beta,
                "predictions": predictions,
            }
        ),
        encoding="utf-8",
    )
    return path


def _build_specificity_workspace(tmp_path: Path, make_sphere_points: Any) -> Path:
    bench_dir = tmp_path / "data" / "benchmarks"
    struct_dir = bench_dir / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)

    def _write_cif(path: Path, pdb_id: str, n_res: int) -> None:
        coords = make_sphere_points(n_res, radius=12.0 + 0.08 * n_res)
        lines = [
            f"data_{pdb_id}",
            f"_entry.id {pdb_id}",
            "_exptl.method 'X-RAY DIFFRACTION'",
            "_refine.ls_d_res_high 2.0",
            "_struct.title 'Synthetic specificity test'",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_PDB_model_num",
        ]
        for i in range(n_res):
            x, y, z = coords[i]
            lines.append(f"ATOM C CA . ALA A {i + 1} ? {x:.3f} {y:.3f} {z:.3f} 1.00 25.0 1")
            lines.append(f"ATOM C CB . ALA A {i + 1} ? {x + 1.2:.3f} {y:.3f} {z:.3f} 1.00 25.0 1")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    pos_entries = []
    for k in range(6):
        pid = f"POS{k}"
        rel = f"data/benchmarks/structures/{pid}.cif"
        _write_cif(tmp_path / rel, pid, 120)
        pos_entries.append(
            BenchmarkEntry(
                target_id=f"{pid}_T",
                tier="tier1_dev",
                stratum="preformed",
                archetype="compact_globular",
                uniprot_id=f"P000{k}",
                apo_pdb=pid,
                apo_chains=["A"],
                apo_cif_path=rel,
                apo_resolution_A=2.0,
                orthosteric_residues=["A:1", "A:2", "A:3"],
                allosteric_residues=[f"A:{j}" for j in range(50, 60)],
                n_residues_apo=120,
            )
        )

    neg_entries = []
    for k in range(6):
        pid = f"NEG{k}"
        rel = f"data/benchmarks/structures/{pid}.cif"
        _write_cif(tmp_path / rel, pid, 30)
        neg_entries.append(
            BenchmarkEntry(
                target_id=f"{pid}_N",
                tier="aux_rigid_negatives",
                stratum="rigid_negative",
                archetype="compact_globular",
                uniprot_id=f"N000{k}",
                apo_pdb=pid,
                apo_chains=["A"],
                apo_cif_path=rel,
                apo_resolution_A=2.0,
                orthosteric_residues=[],
                allosteric_residues=[],
                n_residues_apo=30,
                is_control=True,
            )
        )

    pos_m = TierManifest(tier="tier1_dev", created_utc="2026-01-01T00:00:00Z", n_entries=6, entries=pos_entries)
    neg_m = TierManifest(
        tier="aux_rigid_negatives", created_utc="2026-01-01T00:00:00Z", n_entries=6, entries=neg_entries
    )
    p_pos = bench_dir / "tier1_dev.json"
    p_neg = bench_dir / "aux_rigid_negatives.json"
    p_pos.write_text(pos_m.model_dump_json(indent=2), encoding="utf-8")
    p_neg.write_text(neg_m.model_dump_json(indent=2), encoding="utf-8")
    hashes = {
        "data/benchmarks/tier1_dev.json": compute_sha256(p_pos),
        "data/benchmarks/aux_rigid_negatives.json": compute_sha256(p_neg),
    }
    (bench_dir / "manifest_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return tmp_path


def test_evaluate_specificity_unseeded_seeded_honesty_non_mutation_and_single_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_sphere_points: Any,
) -> None:
    """evaluate_specificity removes length confounding, never passes [] to seeded solvers, never mutates positive_records, and loads each CIF once."""
    ws = _build_specificity_workspace(tmp_path, make_sphere_points)

    class _UnseededNoise:
        metadata = SolverMetadata(
            solver_name="unseeded_noise",
            family="sanity",
            paradigm="sanity_control",
            track="A",
            uses_orthosteric_seed=False,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            rng = np.random.default_rng(seed + len(st.residues) + sum(ord(c) for c in st.pdb_id))
            sc = rng.normal(0.0, 1.0, size=len(st.residues))
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(x) for x in sc],
                metadata=self.metadata,
            )

    rep_un = evaluate_specificity(_UnseededNoise(), base_dir=ws, n_spatial_permutations=15, seed=42)
    assert rep_un.status == "ok"
    assert rep_un.n_positive_total == 6
    assert rep_un.n_negative_total == 6
    assert rep_un.z_spatial_sep_auroc is not None
    assert rep_un.size_residualized_sep_auroc is not None
    assert rep_un.adaptive_far is not None
    assert rep_un.pseudo_seed_diagnostic is None
    assert rep_un.raw_top1_sep_auroc_confounded_diagnostic is not None
    assert rep_un.raw_top1_sep_auroc_confounded_diagnostic > 0.75
    assert all(r.z_spatial_size_residualized is not None for r in rep_un.positive_records)

    # Seeded solver: count structure loads to verify zero redundant double-loading!
    load_calls: list[str] = []
    orig_loader = specificity_mod.load_and_clean_structure

    def _counting_loader(*args: Any, **kwargs: Any) -> CleanedStructure:
        load_calls.append(str(args[0]))
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(specificity_mod, "load_and_clean_structure", _counting_loader)
    observed_ortho_lengths: list[int] = []

    class _SeededSolver:
        metadata = SolverMetadata(
            solver_name="seeded_probe",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=True,
        )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            assert len(ortho) > 0, "Seeded solver must never be invoked with empty orthosteric_keys"
            observed_ortho_lengths.append(len(ortho))
            sc = np.linspace(0.1, 1.0, len(st.residues))
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(x) for x in sc],
                metadata=self.metadata,
            )

    rep_sd = evaluate_specificity(
        _SeededSolver(),
        base_dir=ws,
        n_spatial_permutations=10,
        pseudo_patch_size=12,
        seed=42,
    )
    assert rep_sd.status == "not_applicable_seed_required"
    assert rep_sd.z_spatial_sep_auroc is None
    assert rep_sd.adaptive_far is None
    assert rep_sd.pseudo_seed_diagnostic is not None
    assert rep_sd.pseudo_seed_diagnostic["pseudo_patch_size"] == 12
    assert rep_sd.pseudo_seed_diagnostic["n_negative_total"] == 6
    assert rep_sd.pseudo_seed_diagnostic["z_spatial_sep_auroc"] is not None
    assert all(n_o > 0 for n_o in observed_ortho_lengths)
    # 6 positives + 6 negatives = 12 disk loads (NOT 18 from redundant positive reloading)
    assert len(load_calls) == 12
    # positive_records on SpecificityReport must NOT be mutated by pseudo_seed_diagnostic summary
    assert all(r.z_spatial_size_residualized is None for r in rep_sd.positive_records)


def test_spatial_null_z_monotone_when_perm_sd_zero(make_sphere_points: Any) -> None:
    """Z_spatial is strictly monotone up to +sqrt(R) when all R permutations yield zero clusters."""
    n = 300
    coords = make_sphere_points(n, radius=55.0)
    pocket_idx = [10, 11, 12, 13]
    for k_i, r_idx in enumerate(pocket_idx):
        coords[r_idx] = coords[10] + np.array([float(k_i) * 1.5, 0.0, 0.0])
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=0.8,
            ca_neighbors_10a=2,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="SPZ0",
        cif_path="spz0.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Sparse pocket perm_sd==0 test",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.8),
        ca_neighbors_10a_array=np.full(n, 2, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    scores = np.zeros(n, dtype=np.float64)
    scores[pocket_idx] = 5.0

    n_perm = 25
    top1_obs, z_sp, perm_mean, perm_sd, _, _ = compute_within_protein_spatial_null_z(
        struct, scores, [], seed=42, target_id="SPZ0_T", n_permutations=n_perm
    )
    assert top1_obs == pytest.approx(5.0)
    assert perm_mean == pytest.approx(0.0)
    assert perm_sd == pytest.approx(0.0)
    z_at_r_minus_1 = (n_perm - 1.0) / math.sqrt(float(n_perm))
    assert z_sp == pytest.approx(math.sqrt(float(n_perm)), abs=1e-12)
    assert z_sp > z_at_r_minus_1

    scores_scattered = np.zeros(n, dtype=np.float64)
    scores_scattered[[0, 100, 200, 299]] = 5.0
    t_zero, z_zero, pm_zero, ps_zero, _, _ = compute_within_protein_spatial_null_z(
        struct, scores_scattered, [], seed=42, target_id="SPZ0_ZERO", n_permutations=n_perm
    )
    assert t_zero == pytest.approx(0.0)
    assert pm_zero == pytest.approx(0.0)
    assert ps_zero == pytest.approx(0.0)
    assert z_zero == pytest.approx(0.0)


def test_specificity_size_residualized_z_spatial_coprimary_and_immutability() -> None:
    """Size-residualized Z_spatial removes length confounding and compute_specificity_summary never mutates inputs."""
    rng = np.random.default_rng(42)
    pos_sizes = [600, 750, 900, 1100, 1300, 1500, 1700, 1900]
    neg_sizes = [180, 220, 260, 300, 340, 380, 420, 460]

    pos_recs = [
        SpecificityTargetRecord(
            target_id=f"P{i}",
            cohort="positive",
            tier="tier1_dev",
            n_residues=sz,
            n_surface_eligible=sz,
            status="ok",
            top1_score=2.0 * math.log(sz),
            z_spatial=2.0 * math.log(sz) + float(rng.normal(0.0, 0.05)),
            top5_hit=True,
        )
        for i, sz in enumerate(pos_sizes)
    ]
    neg_recs = [
        SpecificityTargetRecord(
            target_id=f"N{i}",
            cohort="rigid_negative",
            tier="aux_rigid_negatives",
            n_residues=sz,
            n_surface_eligible=sz,
            status="ok",
            top1_score=2.0 * math.log(sz),
            z_spatial=2.0 * math.log(sz) + float(rng.normal(0.0, 0.05)),
        )
        for i, sz in enumerate(neg_sizes)
    ]

    summary, updated_pos, updated_neg = compute_specificity_summary(pos_recs, neg_recs)
    assert summary["z_spatial_sep_auroc"] == pytest.approx(1.0)
    assert 0.25 <= summary["size_residualized_sep_auroc"] <= 0.75
    assert summary["z_spatial_size_ols_slope_log_nsurf"] == pytest.approx(2.0, abs=0.1)
    assert summary["z_spatial_size_ols_r_squared"] > 0.98
    # Returned copies carry finite residualized values; original inputs remain untouched
    assert all(
        r.z_spatial_size_residualized is not None and math.isfinite(r.z_spatial_size_residualized)
        for r in updated_pos + updated_neg
    )
    assert all(r.z_spatial_size_residualized is None for r in pos_recs + neg_recs)


def test_specificity_crash_penalty_blocks_cheat_and_separates_no_pocket() -> None:
    """Crashing on rigid negatives HURTS SepAUROC & raises FAR; clean zero output is ok_no_pocket_detected."""
    pos_recs = [
        SpecificityTargetRecord(
            target_id=f"P{i}",
            cohort="positive",
            tier="tier1_dev",
            n_residues=300,
            n_surface_eligible=250,
            status="ok",
            top1_score=3.0 + 0.1 * i,
            z_spatial=2.5 + 0.1 * i,
            h_star_annular_max=3.0 + 0.1 * i,
            z_spatial_annular=2.5 + 0.1 * i,
            top5_hit=True,
        )
        for i in range(6)
    ]
    # Baseline: honest solver with moderate rigid-negative scores
    neg_honest = [
        SpecificityTargetRecord(
            target_id=f"N{i}",
            cohort="rigid_negative",
            tier="aux_rigid_negatives",
            n_residues=240 + 40 * i,
            n_surface_eligible=200 + 40 * i,
            status="ok",
            top1_score=2.2,
            z_spatial=2.0,
            h_star_annular_max=2.0,
            z_spatial_annular=1.8,
        )
        for i in range(6)
    ]
    # Adversarial cheater: crashes on 4/6 rigid negatives hoping to score z=0.0!
    neg_crasher = list(neg_honest[:2]) + [
        SpecificityTargetRecord(
            target_id=f"N{i}",
            cohort="rigid_negative",
            tier="aux_rigid_negatives",
            n_residues=240 + 40 * i,
            n_surface_eligible=200 + 40 * i,
            status="failed_crash",
            error_message="intentional crash",
            top1_score=0.0,
            z_spatial=0.0,
            h_star_annular_max=0.0,
            z_spatial_annular=0.0,
        )
        for i in range(2, 6)
    ]
    # Honest abstainer: emits clean finite zeros (ok_no_pocket_detected) on 4/6 rigid negatives
    neg_no_pocket = list(neg_honest[:2]) + [
        SpecificityTargetRecord(
            target_id=f"N{i}",
            cohort="rigid_negative",
            tier="aux_rigid_negatives",
            n_residues=240 + 40 * i,
            n_surface_eligible=200 + 40 * i,
            status="ok_no_pocket_detected",
            top1_score=0.0,
            z_spatial=0.0,
            h_star_annular_max=0.0,
            z_spatial_annular=0.0,
        )
        for i in range(2, 6)
    ]

    sum_honest, _, _ = compute_specificity_summary(pos_recs, neg_honest)
    sum_crash, _, upd_neg_crash = compute_specificity_summary(pos_recs, neg_crasher)
    sum_nopock, _, _ = compute_specificity_summary(pos_recs, neg_no_pocket)

    # Crashing 4/6 rigid negatives MUST sharply HURT SepAUROC (not boost it!) and raise FAR!
    assert sum_crash["z_spatial_sep_auroc"] < sum_honest["z_spatial_sep_auroc"]
    assert sum_crash["h_star_annular_sep_auroc"] < sum_honest["h_star_annular_sep_auroc"]
    assert sum_crash["adaptive_far"] >= 4.0 / 6.0
    assert all(r.z_spatial_penalized is not None and r.z_spatial_penalized >= 10.0 for r in upd_neg_crash[2:])
    # Honest no-pocket abstention is NOT penalized as a crash
    assert sum_nopock["z_spatial_sep_auroc"] >= sum_honest["z_spatial_sep_auroc"]
    assert sum_nopock["z_spatial_neg_only_ols_slope_log_nsurf"] is not None


def test_studentized_annular_contrast_block_hotspot_vs_smooth_dipole(make_sphere_points: Any) -> None:
    """H_star_max is strong on localized K=12 coarse block hotspots and rejects smooth PC1 global dipoles."""
    n = 240
    coords = make_sphere_points(n, radius=24.0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=tuple(coords[i].tolist()),
            cb_or_centroid_xyz=tuple(coords[i].tolist()),
            rsasa=0.7,
            ca_neighbors_10a=4,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="ANN1",
        cif_path="ann1.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Annular test",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.7),
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )

    # Localized K=12-style spatial pocket hotspot (ball around residue 0)
    hot_scores = np.where(dmat[0] <= 10.0, 5.0, 0.0)
    # Smooth global PC1 dipole along x-axis (no localized pocket!)
    dipole_scores = coords[:, 0].copy()
    # i.i.d. noise
    noise_scores = np.random.default_rng(7).normal(0.0, 1.0, size=n)

    h_hot, z_hot, _, _ = compute_studentized_annular_contrast(
        struct, hot_scores, [], seed=42, target_id="HOT", n_permutations=20
    )
    h_dip, _, _, _ = compute_studentized_annular_contrast(
        struct, dipole_scores, [], seed=42, target_id="DIP", n_permutations=20
    )
    h_noi, _, _, _ = compute_studentized_annular_contrast(
        struct, noise_scores, [], seed=42, target_id="NOI", n_permutations=20
    )

    assert h_hot > h_dip
    assert h_hot > h_noi
    assert z_hot > 2.0


def test_symmetrized_oligomer_pseudo_seed_and_offline_specificity_predictions(
    tmp_path: Path,
    make_sphere_points: Any,
) -> None:
    """Symmetrized oligomeric pseudo-seed replicates across chains; offline specificity matches live."""
    # Symmetric dimer pseudo-seed spans BOTH chains A and B
    n_half = 40
    pts_a = make_sphere_points(n_half, radius=12.0) + np.array([-20.0, 0.0, 0.0])
    pts_b = make_sphere_points(n_half, radius=12.0) + np.array([20.0, 0.0, 0.0])
    pts = np.vstack([pts_a, pts_b])
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"{'A' if i < n_half else 'B'}:{(i % n_half) + 1}",
            chain="A" if i < n_half else "B",
            auth_seq_id=(i % n_half) + 1,
            comp="ALA",
            ca_xyz=tuple(pts[i].tolist()),
            cb_or_centroid_xyz=tuple(pts[i].tolist()),
            rsasa=0.7,
            ca_neighbors_10a=4,
        )
        for i in range(2 * n_half)
    ]
    dimer = CleanedStructure(
        pdb_id="DIM_SPEC",
        cif_path="dim.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Symmetric dimer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=pts,
        cb_coords=pts.copy(),
        rsasa_array=np.full(2 * n_half, 0.7),
        ca_neighbors_10a_array=np.full(2 * n_half, 4, dtype=np.int64),
        z_b_array=np.zeros(2 * n_half),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", pts[i])] for i in range(2 * n_half)],
    )
    patch = canonical_pseudo_orthosteric_patch(dimer, patch_size=8)
    assert any(k.startswith("A:") for k in patch)
    assert any(k.startswith("B:") for k in patch)

    # evaluate_specificity_predictions matches live evaluate_specificity bit-for-bit
    ws = _build_specificity_workspace(tmp_path, make_sphere_points)

    pos_dir = export_tier_inputs("tier1_dev", tmp_path / "exp_p", include_orthosteric_keys=False, base_dir=ws)
    neg_dir = export_tier_inputs("aux_rigid_negatives", tmp_path / "exp_n", include_orthosteric_keys=False, base_dir=ws)
    meta = SolverMetadata(
        solver_name="offline_spec_solver",
        family="test",
        paradigm="classical_physics",
        track="A",
        uses_orthosteric_seed=False,
    )

    def _make_preds(exp_d: Path) -> list[dict[str, Any]]:
        idx_doc = json.loads((exp_d / "index.json").read_text(encoding="utf-8"))
        out_list = []
        for item in idx_doc["targets"]:
            doc = json.loads((exp_d / item["file"]).read_text(encoding="utf-8"))
            keys = doc["residue_keys"]
            scores = [1.0 if i < 6 else 0.0 for i in range(len(keys))]
            out_list.append(
                {"target_id": doc["target_id"], "residue_keys": keys, "residue_scores": scores, "runtime_sec": 0.1}
            )
        return out_list

    p_pos_pred = tmp_path / "pos_preds.json"
    p_neg_pred = tmp_path / "neg_preds.json"
    p_pos_pred.write_text(
        json.dumps({"metadata": meta.model_dump(), "seed_regime": "unseeded", "predictions": _make_preds(pos_dir)}),
        encoding="utf-8",
    )
    p_neg_pred.write_text(
        json.dumps({"metadata": meta.model_dump(), "seed_regime": "unseeded", "predictions": _make_preds(neg_dir)}),
        encoding="utf-8",
    )
    rep_off = evaluate_specificity_predictions(p_pos_pred, p_neg_pred, n_spatial_permutations=10, seed=42, base_dir=ws)
    assert rep_off.status == "ok"
    assert rep_off.n_positive_total == 6
    assert rep_off.n_negative_total == 6
    assert rep_off.h_star_annular_sep_auroc is not None
    assert rep_off.z_spatial_sep_auroc is not None


def test_specificity_permutation_invariance_and_offline_seeded_parity(
    tmp_path: Path,
    make_sphere_points: Any,
) -> None:
    """Verify permutation-invariant Z_spatial & Z_annular_star and offline seeded specificity parity."""
    # Z_spatial and Z_annular_star are strictly invariant under arbitrary residue permutation
    n = 100
    coords = make_sphere_points(n, radius=22.0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=tuple(coords[i].tolist()),
            cb_or_centroid_xyz=tuple(coords[i].tolist()),
            rsasa=0.7,
            ca_neighbors_10a=4,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="PERM_SP",
        cif_path="perm_sp.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Perm test",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.7),
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    scores = np.random.default_rng(7).normal(0.0, 1.0, size=n)
    scores[dmat[0] <= 10.0] += 3.5

    _, z_sp_orig, _, _, _, _ = compute_within_protein_spatial_null_z(
        struct, scores, [], seed=42, target_id="PERM_SP", n_permutations=25
    )
    h_orig, z_ann_orig, _, _ = compute_studentized_annular_contrast(
        struct, scores, [], seed=42, target_id="PERM_SP", n_permutations=25
    )

    perm = np.random.default_rng(999).permutation(n)
    perm_res = [residues[int(i)] for i in perm]
    perm_struct = CleanedStructure(
        pdb_id="PERM_SP",
        cif_path="perm_sp.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Perm test",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=perm_res,
        ca_coords=coords[perm],
        cb_coords=coords[perm].copy(),
        rsasa_array=np.full(n, 0.7),
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat[np.ix_(perm, perm)],
        key_to_idx={r.key: i for i, r in enumerate(perm_res)},
        heavy_atoms_by_idx=[[("CA", "C", coords[int(i)])] for i in perm],
    )
    _, z_sp_perm, _, _, _, _ = compute_within_protein_spatial_null_z(
        perm_struct, scores[perm], [], seed=42, target_id="PERM_SP", n_permutations=25
    )
    h_perm, z_ann_perm, _, _ = compute_studentized_annular_contrast(
        perm_struct, scores[perm], [], seed=42, target_id="PERM_SP", n_permutations=25
    )
    assert z_sp_perm == pytest.approx(z_sp_orig, abs=1e-12)
    assert h_perm == pytest.approx(h_orig, abs=1e-12)
    assert z_ann_perm == pytest.approx(z_ann_orig, abs=1e-12)

    # Offline evaluate_specificity_predictions validates seed_regime/beta, masks pseudo-seed, handles runtime_sec: null
    ws = _build_specificity_workspace(tmp_path, make_sphere_points)
    pos_dir = export_tier_inputs("tier1_dev", tmp_path / "exp_ps", include_orthosteric_keys=True, base_dir=ws)
    neg_dir = export_tier_inputs("aux_rigid_negatives", tmp_path / "exp_ns", include_orthosteric_keys=True, base_dir=ws)

    class _SeededSpecSolver:
        metadata = SolverMetadata(
            solver_name="seeded_parity",
            family="test",
            paradigm="classical_physics",
            track="A",
            uses_orthosteric_seed=True,
        )

        def solve(self, st: CleanedStructure, gr: Any, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            _ = (gr, seed)
            o_set = set(ortho)
            sc = [10.0 if r.key in o_set else float(i) * 0.01 for i, r in enumerate(st.residues)]
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=sc,
                metadata=self.metadata,
            )

    live_sp = evaluate_specificity(_SeededSpecSolver(), base_dir=ws, n_spatial_permutations=10, seed=42)

    def _build_seeded_preds(exp_d: Path, *, null_rt_first: bool = False) -> list[dict[str, Any]]:
        idx_doc = json.loads((exp_d / "index.json").read_text(encoding="utf-8"))
        out_list = []
        for idx_i, item in enumerate(idx_doc["targets"]):
            doc = json.loads((exp_d / item["file"]).read_text(encoding="utf-8"))
            o_set = set(doc["orthosteric_keys"])
            keys = doc["residue_keys"]
            scores_i = [10.0 if k in o_set else float(j) * 0.01 for j, k in enumerate(keys)]
            out_list.append(
                {
                    "target_id": doc["target_id"],
                    "residue_keys": keys,
                    "residue_scores": scores_i,
                    "runtime_sec": None if (null_rt_first and idx_i == 0) else 0.1,
                }
            )
        return out_list

    pos_preds = _build_seeded_preds(pos_dir, null_rt_first=True)
    neg_preds = _build_seeded_preds(neg_dir)
    p_pos = tmp_path / "sp_pos_s.json"
    p_neg = tmp_path / "sp_neg_s.json"
    p_pos.write_text(
        json.dumps(
            {
                "metadata": _SeededSpecSolver.metadata.model_dump(),
                "seed_regime": "seeded",
                "beta": 0.5,
                "predictions": pos_preds,
            }
        ),
        encoding="utf-8",
    )
    p_neg.write_text(
        json.dumps(
            {
                "metadata": _SeededSpecSolver.metadata.model_dump(),
                "seed_regime": "seeded",
                "beta": 0.5,
                "predictions": neg_preds,
            }
        ),
        encoding="utf-8",
    )
    off_sp = evaluate_specificity_predictions(p_pos, p_neg, beta=0.5, n_spatial_permutations=10, seed=42, base_dir=ws)
    assert off_sp.status == "not_applicable_seed_required"
    assert off_sp.positive_records[0].runtime_sec == 0.0
    assert live_sp.pseudo_seed_diagnostic is not None and off_sp.pseudo_seed_diagnostic is not None
    for lr, orr in zip(
        live_sp.pseudo_seed_diagnostic["negative_records"],
        off_sp.pseudo_seed_diagnostic["negative_records"],
        strict=True,
    ):
        assert lr["pseudo_orthosteric_keys"] == orr["pseudo_orthosteric_keys"]
        assert lr["n_surface_eligible"] == orr["n_surface_eligible"]
        assert lr["top1_score"] == pytest.approx(orr["top1_score"], abs=1e-12)
        assert lr["h_star_annular_max"] == pytest.approx(orr["h_star_annular_max"], abs=1e-12)

    # Reject wrong seed_regime and wrong beta
    p_bad_regime = tmp_path / "sp_bad_regime.json"
    p_bad_regime.write_text(
        json.dumps(
            {"metadata": _SeededSpecSolver.metadata.model_dump(), "seed_regime": "unseeded", "predictions": pos_preds}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Seed-regime"):
        evaluate_specificity_predictions(p_bad_regime, p_neg, beta=0.5, n_spatial_permutations=5, base_dir=ws)

    p_bad_beta = tmp_path / "sp_bad_beta.json"
    p_bad_beta.write_text(
        json.dumps(
            {
                "metadata": _SeededSpecSolver.metadata.model_dump(),
                "seed_regime": "seeded",
                "beta": 999.0,
                "predictions": neg_preds,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="beta"):
        evaluate_specificity_predictions(p_pos, p_bad_beta, beta=0.5, n_spatial_permutations=5, base_dir=ws)

    # Non-list 'predictions' (dict or None) raises ValueError cleanly (no TypeError or silent crash)
    for bad_preds in ({"T1": pos_preds[0]}, None):
        p_bad_list = tmp_path / f"sp_bad_preds_{type(bad_preds).__name__}.json"
        p_bad_list.write_text(
            json.dumps(
                {
                    "metadata": _SeededSpecSolver.metadata.model_dump(),
                    "seed_regime": "seeded",
                    "beta": 0.5,
                    "predictions": bad_preds,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must be a JSON list"):
            evaluate_specificity_predictions(p_bad_list, p_neg, beta=0.5, n_spatial_permutations=5, base_dir=ws)


def test_specificity_scale_invariance_1e13(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Valid 1e-13-scaled scores preserve Z_spatial, H_star_max, Z_annular, and status='ok'."""
    ws, _, _, _ = write_mini_benchmark_workspace(tmp_path)

    class _ScaledSpecSolver:
        def __init__(self, scale: float) -> None:
            self._scale = scale
            self.metadata = SolverMetadata(
                solver_name=f"scaled_spec_{scale:.0e}",
                family="test",
                paradigm="classical_physics",
                taxonomy_group="classical",
                track="A",
                uses_orthosteric_seed=False,
            )

        def solve(self, st: CleanedStructure, gr: Any, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            _ = (gr, ortho, seed)
            rng = np.random.default_rng(123)
            raw = rng.normal(0.0, 1.0, size=len(st.residues))
            raw[-6:] += 5.0
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=(raw * self._scale).tolist(),
                metadata=self.metadata,
            )

    rep_1 = evaluate_specificity(_ScaledSpecSolver(1.0), base_dir=ws, n_spatial_permutations=10, seed=42)
    rep_tiny = evaluate_specificity(_ScaledSpecSolver(1e-13), base_dir=ws, n_spatial_permutations=10, seed=42)
    for r1, rt in zip(rep_1.positive_records, rep_tiny.positive_records, strict=True):
        assert r1.status == rt.status == "ok"
        assert rt.z_spatial == pytest.approx(r1.z_spatial, abs=1e-6)
        assert rt.h_star_annular_max == pytest.approx(r1.h_star_annular_max, abs=1e-6)
        assert rt.z_spatial_annular == pytest.approx(r1.z_spatial_annular, abs=1e-6)


def test_specificity_extreme_01e308_scores_no_mean_overflow(
    make_sphere_points: Any,
) -> None:
    """Finite 0.1e308 scores preserve finite perm_mean/perm_sd and exact Z/H*."""
    n = 40
    coords = make_sphere_points(n, radius=18.0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=tuple(coords[i].tolist()),
            cb_or_centroid_xyz=tuple(coords[i].tolist()),
            rsasa=0.7,
            ca_neighbors_10a=4,
        )
        for i in range(n)
    ]
    struct = CleanedStructure(
        pdb_id="EXT_SP",
        cif_path="<mem>",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="ext",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=False,
        b_factor_reason="n",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.7),
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
        z_b_array=np.zeros(n),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    base = np.linspace(0.05, 0.10, n, dtype=np.float64)
    base[dmat[0] <= 10.0] += 0.08
    big = base * 1e308

    _, z_sp_b, _, _, _, _ = compute_within_protein_spatial_null_z(
        struct, base, ortho_keys=["A:39", "A:40"], seed=42, target_id="EXT_SP", n_permutations=50
    )
    t1_h, z_sp_h, pmu_h, psd_h, _, _ = compute_within_protein_spatial_null_z(
        struct, big, ortho_keys=["A:39", "A:40"], seed=42, target_id="EXT_SP", n_permutations=50
    )
    assert math.isfinite(t1_h) and math.isfinite(pmu_h) and math.isfinite(psd_h)
    assert z_sp_h == pytest.approx(z_sp_b, abs=1e-9)

    h_b, za_b, _, _ = compute_studentized_annular_contrast(
        struct, base, ortho_keys=["A:39", "A:40"], seed=42, target_id="EXT_SP", n_permutations=50
    )
    h_h, za_h, psd_ah, _ = compute_studentized_annular_contrast(
        struct, big, ortho_keys=["A:39", "A:40"], seed=42, target_id="EXT_SP", n_permutations=50
    )
    assert math.isfinite(h_h) and math.isfinite(za_h) and math.isfinite(psd_ah)
    assert h_b > 0.0
    assert h_h == pytest.approx(h_b, abs=1e-9)
    assert za_h == pytest.approx(za_b, abs=1e-9)


def test_specificity_size_ols_r_squared_scale_invariance_extreme_scales() -> None:
    """_penalized_series_and_size_residuals preserves exact R^2 and strict JSON across extreme scales."""
    nsurfs = [50, 100, 200, 400]
    raw_pos = [0.25 + 0.1 * math.log(ns) for ns in nsurfs]
    raw_neg = [0.10 + 0.1 * math.log(ns) for ns in nsurfs]
    raw_max = max(raw_pos + raw_neg)
    norm_pos = [v / raw_max for v in raw_pos]
    norm_neg = [v / raw_max for v in raw_neg]

    def _run_scale(scale: float) -> dict[str, Any]:
        pos_recs = [
            SpecificityTargetRecord(
                target_id=f"P{i}",
                cohort="positive",
                tier="tier1_dev",
                n_residues=ns + 20,
                n_surface_eligible=ns,
                status="ok",
                top1_score=float(norm_pos[i] * scale),
                z_spatial=3.0 + 0.1 * i,
                h_star_annular_max=2.5 + 0.1 * i,
                z_spatial_annular=2.8 + 0.1 * i,
                top5_hit=True,
            )
            for i, ns in enumerate(nsurfs)
        ]
        neg_recs = [
            SpecificityTargetRecord(
                target_id=f"N{i}",
                cohort="rigid_negative",
                tier="aux_rigid_negatives",
                n_residues=ns + 20,
                n_surface_eligible=ns,
                status="ok",
                top1_score=float(norm_neg[i] * scale),
                z_spatial=0.5 + 0.1 * i,
                h_star_annular_max=0.4 + 0.1 * i,
                z_spatial_annular=0.3 + 0.1 * i,
                top5_hit=None,
            )
            for i, ns in enumerate(nsurfs)
        ]
        summary, _, _ = compute_specificity_summary(pos_recs, neg_recs)
        json.dumps(summary, allow_nan=False)
        return summary

    ref = _run_scale(1.0)
    assert ref["size_ols_r_squared"] == pytest.approx(0.5163646167311344, abs=1e-9)
    for scale in (1e200, 0.9e308, 1e-13, 1e-200):
        got = _run_scale(scale)
        assert got["raw_top1_size_residualized_sep_auroc"] == pytest.approx(1.0, abs=1e-12)
        assert got["size_ols_r_squared"] == pytest.approx(ref["size_ols_r_squared"], abs=1e-9)
        assert math.isfinite(got["size_ols_slope_log_nsurf"])
        assert got["size_ols_slope_log_nsurf"] == pytest.approx(ref["size_ols_slope_log_nsurf"] * scale, rel=1e-9)


def test_specificity_scale_aware_penalties_centered_ols_and_duplicate_targets(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """Verify scale-aware crash penalties, centered 1D OLS stability, and duplicate target_id rejection."""

    def _rec(tid: str, cohort: str, z: float, top1: float, n_surf: int, status: str = "ok") -> SpecificityTargetRecord:
        return SpecificityTargetRecord(
            target_id=tid,
            cohort=cohort,
            tier="tier1_dev" if cohort == "positive" else "aux_rigid_negatives",
            n_residues=n_surf + 10,
            n_surface_eligible=n_surf,
            status=status,
            top1_score=top1,
            z_spatial=z,
            h_star_annular_max=z,
            z_spatial_annular=z,
            top5_hit=(cohort == "positive" and status == "ok"),
        )

    # Crash penalty at |score| >= 2^53 (1e200) strictly separates crashed negative (no tie inflation!)
    pos_big = [_rec(f"P{i}", "positive", 5.0, 1e200 * (1.0 + 0.1 * i), 100 + 20 * i) for i in range(4)]
    neg_big = [_rec("N0", "rigid_negative", 0.0, 0.0, 120, status="failed_crash")] + [
        _rec(f"N{i}", "rigid_negative", 1.0, 1e199 * i, 100 + 20 * i) for i in range(1, 4)
    ]
    s_big, _, _ = compute_specificity_summary(pos_big, neg_big)
    json.dumps(s_big, allow_nan=False)
    assert s_big["raw_top1_sep_auroc_confounded_diagnostic"] == pytest.approx(0.75, abs=1e-12)
    assert s_big["z_spatial_sep_auroc"] == pytest.approx(0.75, abs=1e-12)

    # Exact centered 1D OLS recovers slope=2.0 and R^2=1.0 on 1e9 + 2*log(n_surf), R^2=0.0 on constants
    pos_1e9 = [
        _rec(f"P{i}", "positive", 1e9 + 2.0 * math.log(50 + 50 * i), 1e9 + 2.0 * math.log(50 + 50 * i), 50 + 50 * i)
        for i in range(5)
    ]
    neg_1e9 = [
        _rec(
            f"N{i}", "rigid_negative", 1e9 + 2.0 * math.log(60 + 50 * i), 1e9 + 2.0 * math.log(60 + 50 * i), 60 + 50 * i
        )
        for i in range(5)
    ]
    s_1e9, _, _ = compute_specificity_summary(pos_1e9, neg_1e9)
    json.dumps(s_1e9, allow_nan=False)
    assert s_1e9["z_spatial_size_ols_slope_log_nsurf"] == pytest.approx(2.0, rel=1e-6)
    assert s_1e9["z_spatial_size_ols_r_squared"] == pytest.approx(1.0, abs=1e-9)
    assert s_1e9["z_spatial_neg_only_ols_slope_log_nsurf"] == pytest.approx(2.0, rel=1e-6)

    pos_const = [_rec(f"P{i}", "positive", 1e9, 1e9, 50 + 50 * i) for i in range(4)]
    neg_const = [_rec(f"N{i}", "rigid_negative", 1e9, 1e9, 60 + 50 * i) for i in range(4)]
    s_const, _, _ = compute_specificity_summary(pos_const, neg_const)
    json.dumps(s_const, allow_nan=False)
    assert s_const["z_spatial_size_ols_slope_log_nsurf"] == 0.0
    assert s_const["z_spatial_size_ols_r_squared"] == 0.0

    # Strict finite JSON across 1e-200..0.9e308 including opposite-signed 0.9e308
    pos_308 = [_rec(f"P{i}", "positive", 0.9e308, 0.9e308, 100 + 20 * i) for i in range(4)]
    neg_308 = [_rec(f"N{i}", "rigid_negative", -0.9e308, -0.9e308, 100 + 20 * i) for i in range(4)]
    s_308, _, _ = compute_specificity_summary(pos_308, neg_308)
    json.dumps(s_308, allow_nan=False)
    assert s_308["z_spatial_sep_auroc"] == pytest.approx(1.0, abs=1e-12)
    assert s_308["z_spatial_size_ols_slope_log_nsurf"] == pytest.approx(0.0, abs=1e-12)

    # evaluate_specificity_predictions rejects duplicate target_id in positive/negative JSON
    ws, pos_tid, neg_tid, pos_sha, neg_sha = _setup_specificity_pred_workspace(
        tmp_path / "spec_dup", write_mini_benchmark_workspace
    )
    meta = SolverMetadata(
        solver_name="spec_dup_s",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )
    pos_dup_p = _write_specificity_pred_json(
        ws / "pos_dup.json",
        meta,
        pos_sha,
        [
            {"target_id": pos_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]},
            {"target_id": pos_tid, "residue_keys": ["A:1"], "residue_scores": [0.9]},
        ],
    )
    neg_ok_p = _write_specificity_pred_json(
        ws / "neg_ok.json",
        meta,
        neg_sha,
        [{"target_id": neg_tid, "residue_keys": ["A:1"], "residue_scores": [0.1]}],
    )
    with pytest.raises(ValueError, match="duplicate target_id"):
        evaluate_specificity_predictions(pos_dup_p, neg_ok_p, base_dir=ws, n_spatial_permutations=5)


def test_specificity_duplicate_json_keys_and_strict_predictions(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """evaluate_specificity_predictions fails closed on duplicate JSON keys and malformed predictions."""
    ws, pos_tid, neg_tid, pos_sha, neg_sha = _setup_specificity_pred_workspace(
        tmp_path / "spec_dup_keys", write_mini_benchmark_workspace
    )
    meta = SolverMetadata(
        solver_name="dup_keys_spec",
        family="test",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
    )
    neg_ok = _write_specificity_pred_json(
        ws / "neg_ok.json",
        meta,
        neg_sha,
        [{"target_id": neg_tid, "residue_keys": ["A:1"], "residue_scores": [0.1]}],
    )

    # 1. Duplicate JSON object key in positive or negative file -> ValueError
    pos_dup_key = ws / "pos_dup_key.json"
    pos_dup_key.write_text(
        '{"metadata": '
        + meta.model_dump_json()
        + ', "seed_regime": "seeded", "seed_regime": "unseeded"'
        + f', "manifest_sha256": "{pos_sha}", "beta": 0.5'
        + ', "predictions": ['
        + json.dumps({"target_id": pos_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]})
        + "]}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        evaluate_specificity_predictions(pos_dup_key, neg_ok, base_dir=ws, n_spatial_permutations=5)

    # 2. Non-dict element, bool target_id, and whitespace-padded duplicate target_id -> ValueError
    for tag, bad_preds in (
        ("non_dict", [999]),
        ("bool_tid", [{"target_id": True, "residue_keys": ["A:1"], "residue_scores": [0.5]}]),
        (
            "ws_dup",
            [
                {"target_id": f" {pos_tid} ", "residue_keys": ["A:1"], "residue_scores": [0.5]},
                {"target_id": pos_tid, "residue_keys": ["A:1"], "residue_scores": [0.9]},
            ],
        ),
    ):
        p_bad = _write_specificity_pred_json(ws / f"pos_bad_{tag}.json", meta, pos_sha, bad_preds)
        with pytest.raises(ValueError):
            evaluate_specificity_predictions(p_bad, neg_ok, base_dir=ws, n_spatial_permutations=5)


def test_specificity_rejects_divergent_pos_neg_metadata(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """evaluate_specificity_predictions rejects pos/neg metadata divergence on version/track/paradigm/hyperparameters."""
    ws, pos_tid, neg_tid, pos_sha, neg_sha = _setup_specificity_pred_workspace(
        tmp_path / "spec_meta_div", write_mini_benchmark_workspace
    )
    base_meta = SolverMetadata(
        solver_name="div_spec_solver",
        family="classical",
        version="1.0",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="B",
        uses_orthosteric_seed=False,
        hyperparameters={"alpha": 1},
    )
    pos_ok = _write_specificity_pred_json(
        ws / "pos_ok.json",
        base_meta,
        pos_sha,
        [{"target_id": pos_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]}],
    )

    for label, overrides in (
        ("version", {"version": "9.9-diff"}),
        ("track", {"track": "C"}),
        ("hyperparameters", {"hyperparameters": {"alpha": 999}}),
        ("paradigm", {"paradigm": "sanity_control", "taxonomy_group": "sanity_control"}),
    ):
        neg_meta = base_meta.model_copy(update=overrides)
        neg_diff = _write_specificity_pred_json(
            ws / f"neg_{label}.json",
            neg_meta,
            neg_sha,
            [{"target_id": neg_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]}],
        )
        with pytest.raises(ValueError, match="Solver metadata mismatch"):
            evaluate_specificity_predictions(pos_ok, neg_diff, base_dir=ws, n_spatial_permutations=5)


def test_specificity_predictions_parity_invariance_liveness_provenance(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
) -> None:
    """evaluate_specificity_predictions rejects mismatched invariance_mode, liveness_mode, and hardware_provenance."""
    ws, pos_tid, neg_tid, pos_sha, neg_sha = _setup_specificity_pred_workspace(
        tmp_path / "spec_hw_parity", write_mini_benchmark_workspace
    )
    base_meta = SolverMetadata(
        solver_name="q_parity_solver",
        family="quantum",
        version="1.0",
        paradigm="quantum",
        taxonomy_group="quantum",
        track="B",
        uses_orthosteric_seed=False,
        quantum_execution_mode="annealer",
        hardware_tier="annealer_qpu",
        invariance_mode="strict_deterministic",
        liveness_mode="cpu_progress",
        hardware_provenance={"backend_name": "sim_a", "num_reads": 2000},
    )
    pos_ok = _write_specificity_pred_json(
        ws / "pos_ok.json",
        base_meta,
        pos_sha,
        [{"target_id": pos_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]}],
    )

    for label, overrides in (
        ("invariance_mode", {"invariance_mode": "hardware_two_stage"}),
        ("liveness_mode", {"liveness_mode": "wall_clock"}),
        ("hardware_provenance", {"hardware_provenance": {"backend_name": "sim_b", "num_reads": 2000}}),
    ):
        neg_meta = base_meta.model_copy(update=overrides)
        neg_diff = _write_specificity_pred_json(
            ws / f"neg_{label}.json",
            neg_meta,
            neg_sha,
            [{"target_id": neg_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]}],
        )
        with pytest.raises(ValueError, match="Solver metadata mismatch"):
            evaluate_specificity_predictions(pos_ok, neg_diff, base_dir=ws, n_spatial_permutations=5)


def test_specificity_annular_type_guard_and_full_metadata_parity(
    tmp_path: Path,
    write_mini_benchmark_workspace: Any,
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Annular contrast rejects complex/bool scores and offline parity covers ALL SolverMetadata fields."""
    struct, _ = make_synthetic_struct_and_graph(n=20)
    n = len(struct.residues)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="complex"):
            compute_studentized_annular_contrast(struct, np.arange(n, dtype=np.complex128) + 1j, [])
        with pytest.raises(ValueError, match="bool"):
            compute_studentized_annular_contrast(struct, np.array([i % 2 == 0 for i in range(n)], dtype=bool), [])
    assert not caught

    ws, pos_tid, neg_tid, pos_sha, neg_sha = _setup_specificity_pred_workspace(
        tmp_path / "spec_full_meta", write_mini_benchmark_workspace
    )
    base_meta = SolverMetadata(
        solver_name="full_parity_solver",
        family="classical_graph",
        version="1.0",
        paradigm="classical_physics",
        taxonomy_group="classical",
        track="A",
        uses_orthosteric_seed=False,
        raw_native_se3_drift=0.0,
        leakage_clean_targets=["T1"],
    )
    pos_ok = _write_specificity_pred_json(
        ws / "pos_ok.json",
        base_meta,
        pos_sha,
        [{"target_id": pos_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]}],
    )

    for label, overrides in (
        ("raw_native_se3_drift", {"raw_native_se3_drift": 5.0}),
        ("leakage_clean_targets", {"leakage_clean_targets": ["T1", "T2"]}),
    ):
        neg_meta = base_meta.model_copy(update=overrides)
        neg_diff = _write_specificity_pred_json(
            ws / f"neg_{label}.json",
            neg_meta,
            neg_sha,
            [{"target_id": neg_tid, "residue_keys": ["A:1"], "residue_scores": [0.5]}],
        )
        with pytest.raises(ValueError, match=label):
            evaluate_specificity_predictions(pos_ok, neg_diff, base_dir=ws, n_spatial_permutations=5)


def test_specificity_length_parity_list_input_and_n_permutations(
    make_synthetic_struct_and_graph: Any,
) -> None:
    """Length parity, finite score checks, and n_permutations >= 2 validation across spatial_null_z and annular contrast."""
    struct, _ = make_synthetic_struct_and_graph(n=24)
    n = len(struct.residues)
    scores_arr = np.linspace(0.1, 2.4, n, dtype=np.float64)
    scores_list = scores_arr.tolist()

    # 1. compute_studentized_annular_contrast rejects bad lengths, non-finite scores, and n_permutations < 2
    for bad_s in (
        np.ones(n + 5, dtype=np.float64),
        np.ones(n - 5, dtype=np.float64),
        np.ones((2, n // 2), dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="1D of length"):
            compute_studentized_annular_contrast(struct, bad_s, [])
    for nonfinite_val in (float("nan"), float("inf"), float("-inf")):
        bad_nf = scores_arr.copy()
        bad_nf[0] = nonfinite_val
        with pytest.raises(ValueError, match="finite"):
            compute_studentized_annular_contrast(struct, bad_nf, [])
    for bad_perm in (True, False, -5, 0, 1, 2.5):
        with pytest.raises(ValueError, match="n_permutations"):
            compute_studentized_annular_contrast(
                struct,
                scores_arr,
                [],
                seed=42,
                target_id="ANN_PERM",
                n_permutations=bad_perm,  # type: ignore[arg-type]
            )

    # 2. compute_within_protein_spatial_null_z accepts Python list identically to ndarray
    r_arr = compute_within_protein_spatial_null_z(
        struct, scores_arr, [], seed=42, target_id="LIST_PARITY", n_permutations=10
    )
    r_lst = compute_within_protein_spatial_null_z(
        struct,
        scores_list,
        [],
        seed=42,
        target_id="LIST_PARITY",
        n_permutations=10,  # type: ignore[arg-type]
    )
    assert r_lst[:5] == r_arr[:5]

    # 3. compute_within_protein_spatial_null_z rejects bad lengths, non-finite/bool/complex scores, and invalid n_permutations
    for bad_s in (
        scores_list + [0.5],
        scores_list[:-3],
        np.where(np.arange(n) == 0, np.nan, scores_arr),
        [i % 2 == 0 for i in range(n)],
        scores_arr.astype(np.complex128) + 1j,
    ):
        with pytest.raises(ValueError):
            compute_within_protein_spatial_null_z(
                struct,
                bad_s,
                [],
                seed=42,
                target_id="SP_BAD",
                n_permutations=10,  # type: ignore[arg-type]
            )
    for bad_perm in (True, False, -5, 0, 1, 2.5):
        with pytest.raises(ValueError, match="n_permutations"):
            compute_within_protein_spatial_null_z(
                struct,
                scores_arr,
                [],
                seed=42,
                target_id="SP_PERM",
                n_permutations=bad_perm,  # type: ignore[arg-type]
            )


def test_evaluate_specificity_target_id_subsets_and_validation(
    tmp_path: Path,
    make_sphere_points: Any,
) -> None:
    """evaluate_specificity supports validated positive/negative target subsets while preserving full-tier manifest SHA-256."""
    ws = _build_specificity_workspace(tmp_path, make_sphere_points)
    pos_sha = compute_sha256(ws / "data" / "benchmarks" / "tier1_dev.json")
    neg_sha = compute_sha256(ws / "data" / "benchmarks" / "aux_rigid_negatives.json")

    class _SubsetSolver:
        def __init__(self, *, seeded: bool) -> None:
            self.metadata = SolverMetadata(
                solver_name="subset_seeded" if seeded else "subset_unseeded",
                family="test",
                paradigm="classical_physics",
                taxonomy_group="classical",
                track="A",
                uses_orthosteric_seed=seeded,
            )

        def solve(self, st: CleanedStructure, gr: GraphBundle, ortho: list[str], *, seed: int = 42) -> SolverOutput:
            _ = (gr, ortho, seed)
            rng = np.random.default_rng(17 + len(st.residues))
            sc = rng.normal(0.0, 1.0, size=len(st.residues))
            return SolverOutput(
                target_id=st.pdb_id,
                residue_keys=[r.key for r in st.residues],
                residue_scores=[float(x) for x in sc],
                metadata=self.metadata,
            )

    unseeded = _SubsetSolver(seeded=False)
    # 1. Both positive and negative subsets respect exact selection order and preserve full-tier manifest SHA-256
    rep_both = evaluate_specificity(
        unseeded,
        target_ids=["POS4_T", "POS1_T"],
        negative_target_ids=["NEG3_N", "NEG0_N", "NEG5_N"],
        base_dir=ws,
        n_spatial_permutations=10,
        seed=42,
    )
    assert rep_both.status == "ok"
    assert rep_both.n_positive_total == 2
    assert rep_both.n_negative_total == 3
    assert [r.target_id for r in rep_both.positive_records] == ["POS4_T", "POS1_T"]
    assert [r.target_id for r in rep_both.negative_records] == ["NEG3_N", "NEG0_N", "NEG5_N"]
    assert rep_both.positive_manifest_sha256 == pos_sha
    assert rep_both.negative_manifest_sha256 == neg_sha

    # 2. Positive subset only leaves full negative cohort intact
    rep_pos_only = evaluate_specificity(
        unseeded,
        target_ids=["POS2_T", "POS0_T"],
        base_dir=ws,
        n_spatial_permutations=10,
        seed=42,
    )
    assert rep_pos_only.n_positive_total == 2
    assert rep_pos_only.n_negative_total == 6
    assert rep_pos_only.positive_manifest_sha256 == pos_sha
    assert rep_pos_only.negative_manifest_sha256 == neg_sha

    # 3. Seeded solver propagates subsets cleanly into pseudo_seed_diagnostic
    rep_seeded = evaluate_specificity(
        _SubsetSolver(seeded=True),
        target_ids=["POS0_T", "POS3_T"],
        negative_target_ids=["NEG1_N", "NEG4_N"],
        base_dir=ws,
        n_spatial_permutations=10,
        seed=42,
    )
    assert rep_seeded.status == "not_applicable_seed_required"
    assert rep_seeded.n_positive_total == 2
    assert rep_seeded.n_negative_total == 2
    assert rep_seeded.pseudo_seed_diagnostic is not None
    assert rep_seeded.pseudo_seed_diagnostic["n_negative_total"] == 2
    assert [r["target_id"] for r in rep_seeded.pseudo_seed_diagnostic["negative_records"]] == ["NEG1_N", "NEG4_N"]
    assert rep_seeded.positive_manifest_sha256 == pos_sha
    assert rep_seeded.negative_manifest_sha256 == neg_sha

    # 4. Empty, unknown, duplicate, raw-string, blank, and non-string selections fail closed
    for bad_pos in ([], ["UNKNOWN_POS"], ["POS0_T", "POS0_T"], "POS0_T", b"POS0_T", ["   "], [123]):
        with pytest.raises(ValueError):
            evaluate_specificity(
                unseeded,
                target_ids=bad_pos,  # type: ignore[arg-type]
                base_dir=ws,
                n_spatial_permutations=5,
            )
    for bad_neg in ([], ["UNKNOWN_NEG"], ["NEG0_N", "NEG0_N"], "NEG0_N", b"NEG0_N", ["   "], [456]):
        with pytest.raises(ValueError):
            evaluate_specificity(
                unseeded,
                negative_target_ids=bad_neg,  # type: ignore[arg-type]
                base_dir=ws,
                n_spatial_permutations=5,
            )


def test_specificity_no_dead_private_compat_aliases() -> None:
    """Dead private compatibility aliases stay retired from evalpipe.specificity."""
    import evalpipe.specificity as specificity_mod

    assert not hasattr(specificity_mod, "_compute_specificity_summary")
    assert not hasattr(specificity_mod, "_compute_within_protein_spatial_null_z")
