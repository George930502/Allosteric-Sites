"""Idempotent benchmark structure fetcher, presence verifier, and opt-in orphan pruner.

Checks (and optionally downloads) all required mmCIF and AlphaFold v6 files:
- All apo/holo structures referenced by ``data/benchmarks/tier*.json`` and ``data/benchmarks/aux_*.json``
- Offline structural calibration anchors (``1S1M``, ``2QLL``, ``31GZ``)
- AlphaFold v6 model ``.cif`` and PAE ``.json`` for Tier 3 challenge UniProts
  (derived directly from the Tier 3 manifest)

Deletion of orphaned ``data/benchmarks/structures/*.cif`` files is strictly opt-in
via ``--prune`` (previewable without deletion via ``--prune --dry-run``); default
execution never deletes local files. Exits 0 iff all required files are present.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent

OFFLINE_ANCHORS: tuple[tuple[str, str], ...] = (
    ("data/benchmarks/structures/pdb_00001s1m.cif", "1S1M"),
    ("data/benchmarks/structures/pdb_00002qll.cif", "2QLL"),
    ("data/benchmarks/structures/pdb_000031gz.cif", "31GZ"),
)

RCSB_CIF_GZ_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
RCSB_ASM1_CIF_GZ_URL = "https://files.rcsb.org/download/{pdb_id}-assembly1.cif.gz"
ALPHAFOLD_FILE_URL = "https://alphafold.ebi.ac.uk/files/{filename}"


@dataclass(frozen=True)
class StructureAsset:
    """Single required local structure or AlphaFold artifact."""

    rel_path: str
    url: str
    is_gzipped: bool = False


def collect_required_assets(repo_root: Path = REPO_ROOT) -> list[StructureAsset]:
    """Build the deduplicated, sorted list of required v1.3 benchmark and reference structure assets."""
    assets: dict[str, StructureAsset] = {}

    benchmarks_dir = repo_root / "data" / "benchmarks"
    manifest_paths = sorted(list(benchmarks_dir.glob("tier*.json")) + list(benchmarks_dir.glob("aux_*.json")))
    if len(manifest_paths) < 5:
        raise FileNotFoundError(
            f"Expected 5 v1.3 manifests (tier*.json + aux_*.json) in {benchmarks_dir}, found {len(manifest_paths)}"
        )

    alphafold_uniprots: set[str] = set()
    for manifest_path in manifest_paths:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        is_tier3 = payload.get("tier") == "tier3_challenge"
        for entry in payload.get("entries", []):
            if is_tier3:
                raw_uid = str(entry.get("uniprot_id") or "")
                for tok in raw_uid.split("/"):
                    uid = tok.strip().upper()
                    if uid:
                        alphafold_uniprots.add(uid)
            apo_path = entry.get("apo_cif_path")
            apo_pdb = str(entry.get("apo_pdb", "")).strip().upper()
            if apo_path and apo_pdb:
                is_apo_asm1 = str(apo_path).endswith("_asm1.cif")
                apo_url = (
                    RCSB_ASM1_CIF_GZ_URL.format(pdb_id=apo_pdb)
                    if is_apo_asm1
                    else RCSB_CIF_GZ_URL.format(pdb_id=apo_pdb)
                )
                assets.setdefault(
                    apo_path,
                    StructureAsset(
                        rel_path=apo_path,
                        url=apo_url,
                        is_gzipped=True,
                    ),
                )
                if is_apo_asm1:
                    # Also fetch companion asymmetric-unit .cif for unobserved-loop auditing
                    au_path = str(apo_path).replace("_asm1.cif", ".cif")
                    assets.setdefault(
                        au_path,
                        StructureAsset(
                            rel_path=au_path,
                            url=RCSB_CIF_GZ_URL.format(pdb_id=apo_pdb),
                            is_gzipped=True,
                        ),
                    )
            holo_path = entry.get("holo_cif_path")
            holo_pdb = str(entry.get("holo_pdb") or "").strip().upper()
            if holo_path and holo_pdb:
                holo_url = (
                    RCSB_ASM1_CIF_GZ_URL.format(pdb_id=holo_pdb)
                    if str(holo_path).endswith("_asm1.cif")
                    else RCSB_CIF_GZ_URL.format(pdb_id=holo_pdb)
                )
                assets.setdefault(
                    holo_path,
                    StructureAsset(
                        rel_path=holo_path,
                        url=holo_url,
                        is_gzipped=True,
                    ),
                )

    for rel_path, pdb_id in OFFLINE_ANCHORS:
        assets.setdefault(
            rel_path,
            StructureAsset(
                rel_path=rel_path,
                url=RCSB_CIF_GZ_URL.format(pdb_id=pdb_id.upper()),
                is_gzipped=True,
            ),
        )

    for uniprot in sorted(alphafold_uniprots):
        cif_name = f"AF-{uniprot}-F1-model_v6.cif"
        pae_name = f"AF-{uniprot}-F1-predicted_aligned_error_v6.json"
        for filename in (cif_name, pae_name):
            rel_path = f"data/structures/alphafold/{filename}"
            assets.setdefault(
                rel_path,
                StructureAsset(
                    rel_path=rel_path,
                    url=ALPHAFOLD_FILE_URL.format(filename=filename),
                    is_gzipped=False,
                ),
            )

    return [assets[key] for key in sorted(assets)]


def find_orphaned_structures(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return sorted orphaned ``*.cif`` files under ``data/benchmarks/structures/``.

    Scans ONLY ``data/benchmarks/structures/*.cif`` and excludes every path
    referenced by ``collect_required_assets(repo_root)`` (all 5 manifests,
    offline anchors, and companion asymmetric-unit ``.cif`` files). Never touches
    locked manifests, ``.gitkeep``, or any directory outside
    ``data/benchmarks/structures/``.
    """
    assets = collect_required_assets(repo_root)
    struct_dir = repo_root / "data" / "benchmarks" / "structures"
    if not struct_dir.is_dir():
        return []
    required_resolved = {(repo_root / asset.rel_path).resolve() for asset in assets}
    struct_dir_resolved = struct_dir.resolve()
    orphans: list[Path] = []
    for candidate in sorted(struct_dir.glob("*.cif")):
        if not candidate.is_file() or candidate.is_symlink():
            continue
        resolved = candidate.resolve()
        if resolved.parent != struct_dir_resolved:
            continue
        if resolved not in required_resolved:
            orphans.append(candidate)
    return orphans


def _prune_orphaned_structures(repo_root: Path, *, dry_run: bool) -> int:
    """Report or delete orphaned ``*.cif`` files inside ``data/benchmarks/structures/``."""
    orphans = find_orphaned_structures(repo_root)
    total_bytes = sum(p.stat().st_size for p in orphans)
    total_mib = total_bytes / (1024.0 * 1024.0)

    if dry_run:
        if not orphans:
            print("Prune dry-run: 0 orphaned .cif files (0 bytes / 0.00 MiB reclaimable).")
            return 0
        print(
            f"Prune dry-run: {len(orphans)} orphaned .cif files ({total_bytes} bytes / {total_mib:.2f} MiB reclaimable):"
        )
        for orphan in orphans:
            rel = orphan.relative_to(repo_root)
            print(f"  - {rel} ({orphan.stat().st_size} bytes)")
        return len(orphans)

    if not orphans:
        print("Prune: 0 orphaned .cif files removed (0 bytes / 0.00 MiB reclaimed).")
        return 0

    removed = 0
    reclaimed_bytes = 0
    for orphan in orphans:
        size = orphan.stat().st_size
        orphan.unlink()
        removed += 1
        reclaimed_bytes += size
    reclaimed_mib = reclaimed_bytes / (1024.0 * 1024.0)
    print(
        f"Prune: removed {removed} orphaned .cif files ({reclaimed_bytes} bytes / {reclaimed_mib:.2f} MiB reclaimed)."
    )
    return removed


def _is_present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _download_asset(client: httpx.Client, asset: StructureAsset, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = client.get(asset.url, follow_redirects=True)
    response.raise_for_status()
    content = gzip.decompress(response.content) if asset.is_gzipped else response.content
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(dest)


def _is_valid_timeout(timeout_sec: float) -> bool:
    return (
        not isinstance(timeout_sec, bool)
        and isinstance(timeout_sec, (int, float))
        and math.isfinite(timeout_sec)
        and timeout_sec > 0.0
    )


def run(
    check_only: bool = False,
    repo_root: Path = REPO_ROOT,
    timeout_sec: float = 60.0,
    prune: bool = False,
    dry_run: bool = False,
) -> int:
    """Verify, optionally fetch, and optionally prune v1.3 benchmark and reference structures."""
    if not _is_valid_timeout(timeout_sec):
        print(
            f"Error: --timeout must be finite and > 0 (got {timeout_sec!r}).",
            file=sys.stderr,
        )
        return 2
    assets = collect_required_assets(repo_root)
    missing = [asset for asset in assets if not _is_present(repo_root / asset.rel_path)]

    if check_only:
        present_count = len(assets) - len(missing)
        print(f"Structure check: {present_count}/{len(assets)} required files present.")
        if missing:
            print(f"Missing ({len(missing)}):", file=sys.stderr)
            for asset in missing:
                print(f"  - {asset.rel_path}", file=sys.stderr)
        if prune:
            _prune_orphaned_structures(repo_root, dry_run=dry_run)
        return 1 if missing else 0

    if dry_run:
        present_count = len(assets) - len(missing)
        print(
            f"Structure dry-run: {present_count}/{len(assets)} required files present "
            f"({len(missing)} missing; skipped download)."
        )
        if missing:
            print(f"Missing ({len(missing)}):", file=sys.stderr)
            for asset in missing:
                print(f"  - {asset.rel_path}", file=sys.stderr)
        if prune:
            _prune_orphaned_structures(repo_root, dry_run=True)
        return 1 if missing else 0

    downloaded = 0
    failed: list[tuple[StructureAsset, str]] = []
    if missing:
        with httpx.Client(timeout=timeout_sec) as client:
            for asset in missing:
                dest = repo_root / asset.rel_path
                try:
                    _download_asset(client, asset, dest)
                    downloaded += 1
                    print(f"Downloaded: {asset.rel_path}")
                except Exception as exc:
                    failed.append((asset, str(exc)))
                    print(f"FAILED: {asset.rel_path} ({exc})", file=sys.stderr)

    still_missing = [asset for asset in assets if not _is_present(repo_root / asset.rel_path)]
    present_count = len(assets) - len(still_missing)
    print(
        f"Structure sync complete: {present_count}/{len(assets)} present "
        f"({downloaded} downloaded, {len(still_missing)} missing)."
    )
    if prune:
        _prune_orphaned_structures(repo_root, dry_run=False)
    if failed or still_missing:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Check, idempotently download, or opt-in prune v1.3 benchmark mmCIF and AlphaFold v6 structures."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify local presence without downloading missing files.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP download timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help=(
            "Opt-in deletion of orphaned *.cif files in data/benchmarks/structures/ "
            "not referenced by any v1.3 manifest or offline anchor."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview actions (including --prune orphaned files and reclaimable bytes) without writing or deleting.",
    )
    args = parser.parse_args(argv)
    return run(
        check_only=args.check_only,
        repo_root=REPO_ROOT,
        timeout_sec=args.timeout,
        prune=args.prune,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
