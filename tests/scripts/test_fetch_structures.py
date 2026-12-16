"""Unit tests for scripts/fetch_structures.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import fetch_structures as fs


def _write_synthetic_manifests(root: Path) -> None:
    bdir = root / "data" / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    manifests = {
        "tier1_dev.json": {
            "tier": "tier1_dev",
            "entries": [
                {
                    "apo_pdb": "1ABC",
                    "apo_cif_path": "data/benchmarks/structures/pdb_00001abc_asm1.cif",
                    "holo_pdb": "1ABD",
                    "holo_cif_path": "data/benchmarks/structures/pdb_00001abd.cif",
                }
            ],
        },
        "tier2_holdout.json": {"tier": "tier2_holdout", "entries": []},
        "tier3_challenge.json": {
            "tier": "tier3_challenge",
            "entries": [
                {
                    "apo_pdb": "4OBE",
                    "apo_cif_path": "data/structures/pdb_00004obe.cif",
                    "holo_pdb": "6OIM",
                    "holo_cif_path": "data/structures/pdb_00006oim.cif",
                    "uniprot_id": "P01116",
                },
                {
                    "apo_pdb": "1NKP",
                    "apo_cif_path": "data/structures/pdb_00001nkp.cif",
                    "uniprot_id": "P01106/P61244",
                },
            ],
        },
        "aux_rigid_negatives.json": {"tier": "aux_rigid_negatives", "entries": []},
    }
    for fname, payload in manifests.items():
        (bdir / fname).write_text(json.dumps(payload), encoding="utf-8")


def test_collect_required_assets_synthetic_dedup_and_companions(tmp_path: Path) -> None:
    _write_synthetic_manifests(tmp_path)
    assets = fs.collect_required_assets(tmp_path)
    rels = {a.rel_path for a in assets}

    # Companion asymmetric-unit .cif added automatically for _asm1.cif apo entries
    assert "data/benchmarks/structures/pdb_00001abc_asm1.cif" in rels
    assert "data/benchmarks/structures/pdb_00001abc.cif" in rels
    assert "data/benchmarks/structures/pdb_00001abd.cif" in rels
    # Offline anchors included
    for anchor_rel, _ in fs.OFFLINE_ANCHORS:
        assert anchor_rel in rels
    # Tier 3 heterodimer UniProt split produces both AlphaFold models & PAEs
    for uid in ("P01116", "P01106", "P61244"):
        assert f"data/structures/alphafold/AF-{uid}-F1-model_v6.cif" in rels
        assert f"data/structures/alphafold/AF-{uid}-F1-predicted_aligned_error_v6.json" in rels


def test_run_check_only_reports_missing_and_present(tmp_path: Path) -> None:
    _write_synthetic_manifests(tmp_path)
    assert fs.run(check_only=True, repo_root=tmp_path) == 1

    for asset in fs.collect_required_assets(tmp_path):
        p = tmp_path / asset.rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("data_MOCK\n", encoding="utf-8")

    assert fs.run(check_only=True, repo_root=tmp_path) == 0


def test_collect_required_assets_raises_when_manifests_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fs.collect_required_assets(tmp_path)


@pytest.mark.requires_structures
def test_repo_fetch_structures_check_only_passes() -> None:
    assets = fs.collect_required_assets(ROOT)
    assert len(assets) == 170
    assert fs.run(check_only=True, repo_root=ROOT) == 0
