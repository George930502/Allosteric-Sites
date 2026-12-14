"""Idempotent benchmark structure fetcher and presence verifier.

Checks (and optionally downloads) all required mmCIF and AlphaFold v6 files:
- All apo/holo structures referenced by ``data/benchmarks/tier*.json`` and ``data/benchmarks/aux_*.json``
- Offline structural calibration anchors (``1S1M``, ``2QLL``, ``31GZ``)
- Tier 3 challenge structures (``4OBE``, ``6OIM``, ``1OPL``, ``5MO4``, ``5TBY``, ``6C1H``, ``1NKP``)
- AlphaFold v6 model ``.cif`` and PAE ``.json`` for Tier 3 UniProts
  (``P01116``, ``P00519``, ``P12883``, ``P01106``, ``P61244``)

Never deletes existing local files. Exits 0 iff all required files are present.
"""

from __future__ import annotations

import argparse
import gzip
import json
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

TIER3_PDB_IDS: tuple[str, ...] = (
    "4OBE",
    "6OIM",
    "1OPL",
    "5MO4",
    "5TBY",
    "6C1H",
    "1NKP",
)

ALPHAFOLD_UNIPROTS: tuple[str, ...] = (
    "P01116",
    "P00519",
    "P12883",
    "P01106",
    "P61244",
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
    """Build the deduplicated, sorted list of required v1.1 benchmark and reference structure assets."""
    assets: dict[str, StructureAsset] = {}

    benchmarks_dir = repo_root / "data" / "benchmarks"
    manifest_paths = sorted(
        list(benchmarks_dir.glob("tier*.json")) + list(benchmarks_dir.glob("aux_*.json"))
    )
    if len(manifest_paths) < 4:
        raise FileNotFoundError(
            f"Expected 4 v1.1 manifests (tier*.json + aux_*.json) in {benchmarks_dir}, found {len(manifest_paths)}"
        )

    for manifest_path in manifest_paths:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in payload.get("entries", []):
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
                    # Also fetch companion asymmetric-unit .cif for G-E3 unobserved-loop auditing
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

    for pdb_id in TIER3_PDB_IDS:
        rel_path = f"data/structures/pdb_0000{pdb_id.lower()}.cif"
        assets.setdefault(
            rel_path,
            StructureAsset(
                rel_path=rel_path,
                url=RCSB_CIF_GZ_URL.format(pdb_id=pdb_id.upper()),
                is_gzipped=True,
            ),
        )

    for uniprot in ALPHAFOLD_UNIPROTS:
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


def run(check_only: bool = False, repo_root: Path = REPO_ROOT, timeout_sec: float = 60.0) -> int:
    """Verify and optionally fetch all required v1.1 benchmark and reference structures."""
    assets = collect_required_assets(repo_root)
    missing = [asset for asset in assets if not _is_present(repo_root / asset.rel_path)]

    if check_only:
        present_count = len(assets) - len(missing)
        print(f"Structure check: {present_count}/{len(assets)} required files present.")
        if missing:
            print(f"Missing ({len(missing)}):", file=sys.stderr)
            for asset in missing:
                print(f"  - {asset.rel_path}", file=sys.stderr)
            return 1
        return 0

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
    if failed or still_missing:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Check or idempotently download all v1.1 benchmark mmCIF and AlphaFold v6 structures."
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
    args = parser.parse_args(argv)
    return run(check_only=args.check_only, timeout_sec=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
