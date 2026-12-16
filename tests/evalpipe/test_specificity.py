"""Unit and integration tests for evalpipe.specificity calibration, non-mutation, and seed honesty."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import evalpipe.specificity as specificity_mod
from evalpipe.contract import SolverMetadata, SolverOutput, SpecificityTargetRecord
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.manifests import compute_sha256
from evalpipe.models import BenchmarkEntry, ResidueInfo, ResolutionTier, TierManifest
from evalpipe.specificity import (
    compute_specificity_summary,
    compute_within_protein_spatial_null_z,
    evaluate_specificity,
)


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
    neg_m = TierManifest(tier="aux_rigid_negatives", created_utc="2026-01-01T00:00:00Z", n_entries=6, entries=neg_entries)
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
    assert all(r.z_spatial_size_residualized is not None and math.isfinite(r.z_spatial_size_residualized) for r in updated_pos + updated_neg)
    assert all(r.z_spatial_size_residualized is None for r in pos_recs + neg_recs)
