"""Unit tests for scripts/build_manifests.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_manifests as bm


def test_dead_helpers_removed_and_defaults_updated() -> None:
    assert not hasattr(bm, "ALLO_HARD_BLOCKLIST")
    assert not hasattr(bm, "fetch_rcsb_oligomeric_states")
    assert not hasattr(bm, "check_assembly_fidelity")
    assert hasattr(bm, "build_manifests")

    args = bm.parse_args([])
    assert args.max_rigid_negatives == 14
    assert args.write_locked is False


def test_check_ligand_purity_blocks_solvents_lipids_and_out_of_range_mw() -> None:
    ok_solv, reason_solv = bm.check_ligand_purity("GOL")
    assert ok_solv is False
    assert "SOLVENT" in reason_solv

    ok_lip, reason_lip = bm.check_ligand_purity("PLM")
    assert ok_lip is False
    assert "LIPID" in reason_lip

    ok_mw, reason_mw = bm.check_ligand_purity("DRG", {"formula_weight": 1500.0})
    assert ok_mw is False
    assert "MW_HIGH" in reason_mw

    ok_good, reason_good = bm.check_ligand_purity("DRG", {"formula_weight": 350.0})
    assert ok_good is True
    assert reason_good == "OK"


def test_redact_holdout_pair_protects_tier2_holdout() -> None:
    pair = {
        "tier_a": "tier1_dev",
        "target_a": "1SUG_1T49_892",
        "tier_b": "tier2_holdout",
        "target_b": "SECRET_ID",
    }
    redacted = bm._redact_holdout_pair(pair)
    assert redacted is not None
    assert redacted["target_a"] == "1SUG_1T49_892"
    assert redacted["target_b"] == "REDACTED_TIER2_HOLDOUT"
    assert "SECRET_ID" not in str(redacted)


def test_main_refuses_overwrite_locked_dir_without_flag(tmp_path: Path) -> None:
    dummy_pool = tmp_path / "pool.json"
    dummy_pool.write_text("[]", encoding="utf-8")
    rc = bm.main(["--candidate-pool", str(dummy_pool)])
    assert rc == 2
