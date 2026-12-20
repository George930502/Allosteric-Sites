"""Shared pytest fixtures and synthetic structure/report builders for evalpipe tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from evalpipe import HARNESS_VERSION
from evalpipe.contract import (
    EvaluationRunReport,
    SolverMetadata,
    TargetEvalRecord,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph
from evalpipe.manifests import compute_sha256
from evalpipe.models import BenchmarkEntry, ResidueInfo, ResolutionTier, TierManifest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "data" / "benchmarks"
STRUCT_DIR = REPO_ROOT / "data" / "structures"
BENCH_STRUCT_DIR = BENCH_DIR / "structures"
AF_DIR = STRUCT_DIR / "alphafold"

OPL_MYRISTOYL_20 = [
    "A:351",
    "A:356",
    "A:359",
    "A:360",
    "A:363",
    "A:448",
    "A:451",
    "A:452",
    "A:453",
    "A:454",
    "A:456",
    "A:481",
    "A:482",
    "A:483",
    "A:484",
    "A:487",
    "A:512",
    "A:521",
    "A:525",
    "A:529",
]
OPL_ATP_ORTHO = [
    "A:267",
    "A:268",
    "A:272",
    "A:275",
    "A:288",
    "A:289",
    "A:290",
    "A:305",
    "A:309",
    "A:318",
    "A:332",
    "A:334",
    "A:335",
    "A:336",
    "A:337",
    "A:338",
    "A:340",
    "A:389",
    "A:399",
    "A:400",
    "A:401",
]
OBE_SWITCH2_DISTAL_14 = [
    "B:58",
    "B:59",
    "B:60",
    "B:61",
    "B:62",
    "B:63",
    "B:68",
    "B:69",
    "B:72",
    "B:95",
    "B:96",
    "B:99",
    "B:100",
    "B:103",
]
OBE_GDP_ORTHO = [
    "B:11",
    "B:12",
    "B:13",
    "B:14",
    "B:15",
    "B:16",
    "B:17",
    "B:18",
    "B:28",
    "B:29",
    "B:30",
    "B:31",
    "B:32",
    "B:34",
    "B:116",
    "B:117",
    "B:119",
    "B:120",
    "B:145",
    "B:146",
    "B:147",
]


def _make_sphere_points(n: int, radius: float = 20.0) -> np.ndarray:
    """Deterministic Fibonacci sphere points in 3D."""
    idx = np.arange(n, dtype=np.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / max(1, n - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * idx
    x = np.cos(theta) * r
    z = np.sin(theta) * r
    return np.column_stack([x, y, z]) * radius


def _make_synthetic_struct_and_graph(
    n: int = 8,
    *,
    chains: list[str] | None = None,
    cif_path: str = "synthetic.cif",
    pdb_id: str = "SYN1",
    radius: float | None = None,
    beta: float = 0.5,
) -> tuple[CleanedStructure, GraphBundle]:
    """Build a deterministic synthetic CleanedStructure and canonical GraphBundle."""
    ch_list = chains or ["A"]
    if radius is not None:
        coords = _make_sphere_points(n, radius=radius)
    else:
        coords = np.array(
            [[float(i) * 3.8, float((i % 3) * 1.5), 0.0] for i in range(n)],
            dtype=np.float64,
        )
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues: list[ResidueInfo] = []
    per_ch = max(1, n // len(ch_list))
    for i in range(n):
        ch = ch_list[min(i // per_ch, len(ch_list) - 1)]
        seq_id = (i % per_ch) + 1
        residues.append(
            ResidueInfo(
                key=f"{ch}:{seq_id}",
                chain=ch,
                auth_seq_id=seq_id,
                comp="ALA",
                ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
                cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
                rsasa=0.5,
                ca_neighbors_10a=4,
            )
        )
    struct = CleanedStructure(
        pdb_id=pdb_id,
        cif_path=cif_path,
        chains=ch_list,
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic test protein",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(n)],
    )
    graph = build_structural_graph(struct, beta=beta)
    return struct, graph


def _make_synthetic_run_report(
    *,
    solver_name: str,
    track: str,
    tier: str = "tier1_dev",
    eval_mode: str = "fast",
    manifest_sha256: str = "abc123",
    pr_aucs: list[float],
    aurocs: list[float],
    max_jis: list[float],
    harness_version: str = HARNESS_VERSION,
) -> EvaluationRunReport:
    """Build a synthetic EvaluationRunReport for comparison and CLI tests."""
    n = len(pr_aucs)
    strata = ["preformed" if i < n // 2 else "cryptic" for i in range(n)]
    records: list[TargetEvalRecord] = []
    for i in range(n):
        records.append(
            TargetEvalRecord(
                target_id=f"T{i:02d}",
                tier=tier,
                stratum=strata[i],  # type: ignore[arg-type]
                archetype="compact_globular",
                apo_pdb=f"1A{i:02d}",
                resolution_tier="R1",
                b_factor_valid=True,
                n_residues=200,
                status="ok",
                runtime_sec=0.01,
                pr_auc=pr_aucs[i],
                auroc=aurocs[i],
                ef_5pct=2.0,
                ef_10pct=1.5,
                max_ji_top5=max_jis[i],
                top1_hit=max_jis[i] > 0.0,
                top3_hit=max_jis[i] > 0.0,
                top5_hit=max_jis[i] > 0.0,
                pi_p=0.04 + 0.005 * (i % 5),
                n_distal_eligible=140 + 10 * (i % 4),
                n_allosteric_distal=8,
                covariates={
                    "assembly_truncated": i % 2 == 0,
                    "stripped_metal_or_cofactor": i % 3 == 0,
                    "has_organic_cosolvent_in_pocket": False,
                    "homolog_cluster": "FBPase_class1" if i < 4 else f"P000{i}",
                },
            )
        )
    meta = SolverMetadata(
        solver_name=solver_name,
        family="test",
        paradigm="classical_physics",
        track=track,  # type: ignore[arg-type]
        uses_orthosteric_seed=False,
        uses_custom_graph=(track == "B"),
        uses_external_ml=False,
    )
    return EvaluationRunReport(
        harness_version=harness_version,
        timestamp_utc="2026-12-06T00:00:00Z",
        git_commit_sha="deadbeef",
        git_dirty=False,
        tier=tier,  # type: ignore[arg-type]
        eval_mode=eval_mode,  # type: ignore[arg-type]
        manifest_sha256=manifest_sha256,
        solver_metadata=meta,
        n_targets_total=n,
        n_evaluated=n,
        n_blind=0,
        n_failed=0,
        aggregate_summary={
            "overall": {
                "n": n,
                "mean_pr_auc": float(np.mean(pr_aucs)),
                "mean_auroc": float(np.mean(aurocs)),
                "mean_max_ji_top5": float(np.mean(max_jis)),
            }
        },
        records=records,
    )


def _write_mini_benchmark_workspace(
    tmp_path: Path,
    *,
    with_secondary: bool = False,
) -> tuple[Path, list[str], list[str], list[str]]:
    """Create a minimal 1-target synthetic workspace with valid mmCIF and SHA-256 manifest."""
    struct_dir = tmp_path / "data" / "structures"
    bench_dir = tmp_path / "data" / "benchmarks"
    struct_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    # 36 residues arranged cleanly in 3 spatial regions:
    # A:1..4 ortho at x=0, A:5..9 primary allo at x=30, A:10..14 secondary allo at y=30, A:15..36 background
    lines = [
        "data_SYN1",
        "_exptl.method 'X-RAY DIFFRACTION'",
        "_refine.ls_d_res_high 1.80",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    pts: list[tuple[float, float, float]] = []
    for i in range(4):
        pts.append((float(i * 1.5), 0.0, 0.0))
    for i in range(5):
        pts.append((30.0 + float(i * 1.5), 0.0, 0.0))
    for i in range(5):
        pts.append((0.0, 30.0 + float(i * 1.5), 0.0))
    for i in range(22):
        ang = 2.0 * math.pi * i / 22.0
        pts.append((15.0 + 18.0 * math.cos(ang), 15.0 + 18.0 * math.sin(ang), 18.0))

    atom_id = 1
    for seq_idx, (x, y, z) in enumerate(pts, start=1):
        b_val = 20.0 + (seq_idx % 7) * 2.5
        for aname, elem, dx, dy, dz in (
            ("N", "N", -1.2, 0.0, 0.0),
            ("CA", "C", 0.0, 0.0, 0.0),
            ("C", "C", 1.2, 0.0, 0.0),
            ("O", "O", 1.2, -1.0, 0.0),
            ("CB", "C", 0.0, 1.5, 0.0),
        ):
            lines.append(
                f"ATOM {atom_id} {elem} {aname} . ALA A {seq_idx} ? "
                f"{x + dx:.3f} {y + dy:.3f} {z + dz:.3f} 1.00 {b_val:.2f} {seq_idx} A 1"
            )
            atom_id += 1

    cif_rel = "data/structures/pdb_syn1.cif"
    (tmp_path / cif_rel).write_text("\n".join(lines) + "\n", encoding="utf-8")

    ortho_keys = [f"A:{i}" for i in range(1, 5)]
    allo_keys = [f"A:{i}" for i in range(5, 10)]
    sec_keys = [f"A:{i}" for i in range(10, 15)] if with_secondary else []

    pos_entry = BenchmarkEntry(
        target_id="SYN1_POS",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00001",
        apo_pdb="SYN1",
        apo_chains=["A"],
        apo_cif_path=cif_rel,
        apo_resolution_A=1.8,
        orthosteric_residues=ortho_keys,
        allosteric_residues=allo_keys,
        allosteric_sites=[allo_keys],
        known_secondary_allosteric_residues=sec_keys,
        n_residues_apo=len(pts),
    )
    neg_entry = BenchmarkEntry(
        target_id="SYN1_NEG",
        tier="aux_rigid_negatives",
        stratum="rigid_negative",
        archetype="compact_globular",
        uniprot_id="P00002",
        apo_pdb="SYN1",
        apo_chains=["A"],
        apo_cif_path=cif_rel,
        apo_resolution_A=1.8,
        orthosteric_residues=[],
        allosteric_residues=[],
        n_residues_apo=len(pts),
        is_control=True,
    )
    p_pos = bench_dir / "tier1_dev.json"
    p_neg = bench_dir / "aux_rigid_negatives.json"
    p_pos.write_text(
        TierManifest(
            tier="tier1_dev",
            created_utc="2026-01-01T00:00:00Z",
            n_entries=1,
            entries=[pos_entry],
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    p_neg.write_text(
        TierManifest(
            tier="aux_rigid_negatives",
            created_utc="2026-01-01T00:00:00Z",
            n_entries=1,
            entries=[neg_entry],
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    hashes = {
        "data/benchmarks/tier1_dev.json": compute_sha256(p_pos),
        "data/benchmarks/aux_rigid_negatives.json": compute_sha256(p_neg),
    }
    (bench_dir / "manifest_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return tmp_path, ortho_keys, allo_keys, sec_keys


@pytest.fixture
def repo_paths() -> dict[str, Path]:
    return {
        "root": REPO_ROOT,
        "bench_dir": BENCH_DIR,
        "struct_dir": STRUCT_DIR,
        "bench_struct_dir": BENCH_STRUCT_DIR,
        "af_dir": AF_DIR,
    }


@pytest.fixture
def ref_site_keys() -> dict[str, list[str]]:
    return {
        "opl_myristoyl": OPL_MYRISTOYL_20,
        "opl_ortho": OPL_ATP_ORTHO,
        "obe_switch2": OBE_SWITCH2_DISTAL_14,
        "obe_ortho": OBE_GDP_ORTHO,
    }


@pytest.fixture
def make_sphere_points() -> Any:
    return _make_sphere_points


@pytest.fixture
def make_synthetic_struct_and_graph() -> Any:
    return _make_synthetic_struct_and_graph


@pytest.fixture
def make_synthetic_run_report() -> Any:
    return _make_synthetic_run_report


@pytest.fixture
def write_mini_benchmark_workspace() -> Any:
    return _write_mini_benchmark_workspace


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner(env={"NO_COLOR": "1", "TERM": "dumb"})
