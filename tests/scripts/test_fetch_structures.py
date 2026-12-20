"""Unit tests for scripts/fetch_structures.py."""

from __future__ import annotations

import json
from pathlib import Path

import fetch_structures as fs
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_manifests(root: Path) -> dict[str, bytes]:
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
        "aux_kinase_allostery.json": {"tier": "aux_kinase_allostery", "entries": []},
    }
    raw_by_name: dict[str, bytes] = {}
    for fname, payload in manifests.items():
        raw = json.dumps(payload).encode("utf-8")
        (bdir / fname).write_bytes(raw)
        raw_by_name[fname] = raw
    return raw_by_name


def _populate_required_assets(root: Path) -> None:
    for asset in fs.collect_required_assets(root):
        path = root / asset.rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data_MOCK\n", encoding="utf-8")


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

    _populate_required_assets(tmp_path)
    assert fs.run(check_only=True, repo_root=tmp_path) == 0


def test_collect_required_assets_raises_when_manifests_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fs.collect_required_assets(tmp_path)


@pytest.mark.requires_structures
def test_repo_fetch_structures_check_only_passes() -> None:
    assets = fs.collect_required_assets(ROOT)
    assert len(assets) == 210
    assert fs.run(check_only=True, repo_root=ROOT) == 0


def test_invalid_timeout_rejected_with_exit_code_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-finite, non-positive, or boolean --timeout values exit with code 2."""
    _write_synthetic_manifests(tmp_path)
    _populate_required_assets(tmp_path)

    for bad_timeout in (-1.0, 0.0, float("nan"), float("inf"), float("-inf"), True):
        capsys.readouterr()
        rc = fs.run(check_only=True, repo_root=tmp_path, timeout_sec=bad_timeout)  # type: ignore[arg-type]
        assert rc == 2, f"Expected rc=2 for timeout_sec={bad_timeout!r}, got {rc}"
        assert "--timeout" in capsys.readouterr().err

    for bad_argv in (
        ["--check-only", "--timeout", "-1"],
        ["--check-only", "--timeout", "0"],
        ["--check-only", "--timeout", "nan"],
        ["--check-only", "--timeout", "inf"],
        ["--check-only", "--timeout=-inf"],
    ):
        rc_cli = fs.main(bad_argv)
        assert rc_cli == 2, f"Expected CLI rc=2 for {bad_argv}, got {rc_cli}"


def test_find_orphaned_structures_scopes_to_unreferenced_benchmark_cifs(tmp_path: Path) -> None:
    _write_synthetic_manifests(tmp_path)
    # Missing structures directory returns empty list cleanly
    assert fs.find_orphaned_structures(tmp_path) == []

    _populate_required_assets(tmp_path)
    struct_dir = tmp_path / "data" / "benchmarks" / "structures"
    gitkeep = struct_dir / ".gitkeep"
    gitkeep.write_text("", encoding="utf-8")
    non_cif = struct_dir / "README.txt"
    non_cif.write_text("keep\n", encoding="utf-8")
    outside_extra = tmp_path / "data" / "structures" / "pdb_00009zzz.cif"
    outside_extra.parent.mkdir(parents=True, exist_ok=True)
    outside_extra.write_text("outside\n", encoding="utf-8")

    orphan_a = struct_dir / "pdb_00009old.cif"
    orphan_b = struct_dir / "pdb_00009old_asm1.cif"
    orphan_a.write_bytes(b"A" * 1024)
    orphan_b.write_bytes(b"B" * 2048)

    orphans = fs.find_orphaned_structures(tmp_path)
    assert orphans == [orphan_a, orphan_b]
    assert gitkeep not in orphans
    assert non_cif not in orphans
    assert outside_extra not in orphans


def test_default_run_never_deletes_orphaned_structures(tmp_path: Path) -> None:
    _write_synthetic_manifests(tmp_path)
    _populate_required_assets(tmp_path)
    orphan = tmp_path / "data" / "benchmarks" / "structures" / "pdb_00009old.cif"
    orphan.write_bytes(b"X" * 4096)

    assert fs.run(repo_root=tmp_path) == 0
    assert orphan.is_file()
    assert fs.run(check_only=True, repo_root=tmp_path) == 0
    assert orphan.is_file()
    assert fs.run(dry_run=True, repo_root=tmp_path) == 0
    assert orphan.is_file()


def test_prune_dry_run_reports_orphans_and_bytes_without_deleting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_bytes = _write_synthetic_manifests(tmp_path)
    _populate_required_assets(tmp_path)
    struct_dir = tmp_path / "data" / "benchmarks" / "structures"
    orphan_a = struct_dir / "pdb_00008old.cif"
    orphan_b = struct_dir / "pdb_00009old.cif"
    orphan_a.write_bytes(b"A" * 1500)
    orphan_b.write_bytes(b"B" * 2500)

    monkeypatch.setattr(fs, "REPO_ROOT", tmp_path)
    rc = fs.main(["--prune", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Prune dry-run: 2 orphaned .cif files" in out
    assert "4000 bytes" in out
    assert "pdb_00008old.cif" in out
    assert "pdb_00009old.cif" in out
    # Nothing deleted and manifests untouched
    assert orphan_a.is_file()
    assert orphan_b.is_file()
    for fname, expected in manifest_bytes.items():
        assert (tmp_path / "data" / "benchmarks" / fname).read_bytes() == expected


def test_prune_removes_only_orphans_and_preserves_required_assets_and_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_bytes = _write_synthetic_manifests(tmp_path)
    _populate_required_assets(tmp_path)
    struct_dir = tmp_path / "data" / "benchmarks" / "structures"
    gitkeep = struct_dir / ".gitkeep"
    gitkeep.write_text("", encoding="utf-8")
    outside_cif = tmp_path / "data" / "structures" / "pdb_00009ext.cif"
    outside_cif.write_text("data_EXT\n", encoding="utf-8")

    orphan = struct_dir / "pdb_00007old.cif"
    orphan.write_bytes(b"Z" * (1024 * 1024))

    monkeypatch.setattr(fs, "REPO_ROOT", tmp_path)
    rc = fs.main(["--prune"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Prune: removed 1 orphaned .cif files" in out
    assert "1.00 MiB reclaimed" in out

    # Orphan removed
    assert not orphan.exists()
    # Required apo, companion AU, holo, offline anchors, .gitkeep, and outside files preserved
    for asset in fs.collect_required_assets(tmp_path):
        assert (tmp_path / asset.rel_path).is_file(), f"Required asset missing: {asset.rel_path}"
    assert gitkeep.is_file()
    assert outside_cif.is_file()
    # All locked manifests byte-for-byte untouched
    for fname, expected in manifest_bytes.items():
        assert (tmp_path / "data" / "benchmarks" / fname).read_bytes() == expected

    # Second prune run is idempotent with 0 orphans
    capsys.readouterr()
    assert fs.run(prune=True, repo_root=tmp_path) == 0
    assert "0 orphaned .cif files removed" in capsys.readouterr().out
