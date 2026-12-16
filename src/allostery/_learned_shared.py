"""Shared learned-solver utilities, environment resolution, leakage tables, and SE(3) checks.

Centralizes environment/subprocess helpers, audited ``tier1_dev`` zero-leakage target
tables, verified checkpoint SHA-256 provenance, canonical sequence extraction, and
SE(3) drift utilities so ``allostery.ml``, ``allostery.dl``, and ``allostery.hybrid``
remain clean sibling domains without cross-importing one another or ``allostery.classical``.

Every external binary, conda/venv Python interpreter, and model checkpoint under
``.tools/`` is resolved lazily so this module and all learned/hybrid solvers import
cleanly in offline CI with only base dependencies.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery._shared import (
    DEFAULT_SOLVER_TIMEOUT_SEC,
    REPO_ROOT,
    apply_se3_permutation,
    biophys_python_path,
    build_pdb_residue_lookup,
    canonical_permutation,
    canonicalize_se3_structure,
    degrade_structure_to_r3,
    resolve_orthosteric_indices,
    resolve_solver_timeout_sec,
    resolve_tool,
    structure_coord_hash,
    tools_root,
    write_cleaned_pdb,
)
from allostery.interface import SolverOutput
from evalpipe.hygiene import CleanedStructure

# Shared ESM-2 sliding-window embedding helper snippet for UniSite-1D and UniSite-3D workers.
UNISITE_EMBED_SEQ_SNIPPET: str = r"""
def _embed_seq(seq_str):
    max_w = 1022
    L = len(seq_str)
    if L <= max_w:
        _, _, toks = batch_converter([("p", seq_str)])
        with torch.no_grad():
            out = esm_model(toks, repr_layers=[33])
        return out["representations"][33][0, 1:1 + L].cpu()
    acc = torch.zeros((L, 1280), dtype=torch.float32)
    cnt = torch.zeros((L, 1), dtype=torch.float32)
    stride = 512
    starts = list(range(0, max(1, L - max_w + 1), stride))
    if starts[-1] + max_w < L:
        starts.append(L - max_w)
    for st in starts:
        ed = min(L, st + max_w)
        _, _, toks = batch_converter([("p", seq_str[st:ed])])
        with torch.no_grad():
            out = esm_model(toks, repr_layers=[33])
        acc[st:ed] += out["representations"][33][0, 1:1 + (ed - st)].cpu()
        cnt[st:ed] += 1.0
    return acc / cnt.clamp(min=1.0)
"""

# Exact audited zero-leakage target lists on v1.2 tier1_dev (n=25):
# - L2/L3-clean (TIER1_LEAKAGE_CLEAN_TARGETS): zero exact PDB ID (L3) and zero
#   UniProt accession (L2) overlap with each solver's documented training corpus.
#   For UNDISCLOSED_SPLIT solvers (fpocket, fpocket_drug_score), uses the
#   transparent temporal post-2010 deposition proxy (both apo & holo deposited > 2010-12-31).
# - Strict-L0 (TIER1_STRICT_L0_CLEAN_TARGETS): subset of L2/L3-clean additionally
#   excluding L1_HOMOLOG targets (tag-free SeqID >= 30% via RCSB MMseqs2 OR shared
#   primary CATH/Pfam superfamily).
_POST2010_TEMPORAL_PROXY_TARGETS: list[str] = [
    "3V55_7AK1_RJH",
    "3ZCD_3ZOU_6H6",
    "4AVA_4AVB_CMP",
    "4F91_5URJ_8LS",
    "4M5X_5N9R_8RN",
    "6Y2E_7AGA_LZE",
    "7DE1_7UXZ_GKP",
    "7PND_7POQ_7WK",
    "7PZR_7A8P_R4Q",
    "9FSK_9FSJ_TJQ",
    "9SHM_4PCU_SAM",
]

_SCPDB_V2017_L2_L3_CLEAN: list[str] = [
    "1B4A_1B4B_ARG",
    "1E2X_1H9G_COA",
    "1NH7_1NH8_HIS",
    "1SUG_1T49_892",
    "1VQQ_6Q9N_QLN",
    "1YH2_5NGZ_2BG",
    "2QXF_3HL8_BBP",
    "4F91_5URJ_8LS",
    "4M5X_5N9R_8RN",
    "6Y2E_7AGA_LZE",
    "7DE1_7UXZ_GKP",
    "7PND_7POQ_7WK",
    "7PZR_7A8P_R4Q",
    "9FSK_9FSJ_TJQ",
    "9SHM_4PCU_SAM",
]

_SCPDB_V2017_STRICT_L0_CLEAN: list[str] = [
    "1VQQ_6Q9N_QLN",
    "2QXF_3HL8_BBP",
    "7PND_7POQ_7WK",
    "7PZR_7A8P_R4Q",
]

TIER1_LEAKAGE_CLEAN_TARGETS: dict[str, list[str] | None] = {
    "fpocket": list(_POST2010_TEMPORAL_PROXY_TARGETS),
    "fpocket_drug_score": list(_POST2010_TEMPORAL_PROXY_TARGETS),
    "p2rank": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "5DTI_1N5M_GMN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "allopred": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "5DTI_1N5M_GMN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "pocketminer": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "5DTI_1N5M_GMN",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "pesto": [
        "1XTT_1VST_GTP",
        "3ZCD_3ZOU_6H6",
        "7PND_7POQ_7WK",
    ],
    "grasp": list(_SCPDB_V2017_L2_L3_CLEAN),
    "vn_egnn": list(_SCPDB_V2017_L2_L3_CLEAN),
    "kalasanty": list(_SCPDB_V2017_L2_L3_CLEAN),
    "puresnet_v1": list(_SCPDB_V2017_L2_L3_CLEAN),
    "deeppocket": list(_SCPDB_V2017_L2_L3_CLEAN),
    "unisite_3d": [
        "1NB4_2DXS_JTP",
        "3V55_7AK1_RJH",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "6Y2E_7AGA_LZE",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
    ],
    "unisite_1d": [
        "1NB4_2DXS_JTP",
        "3V55_7AK1_RJH",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "6Y2E_7AGA_LZE",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
    ],
    "bindembed21": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1SUG_1T49_892",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "5DTI_1N5M_GMN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "deepallo": [
        "1YH2_5NGZ_2BG",
        "2HIG_6QU3_JJ5",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
    ],
    "cryptobench": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2QXF_3HL8_BBP",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "5DTI_1N5M_GMN",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "seq2pocket_cbs": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2QXF_3HL8_BBP",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "5DTI_1N5M_GMN",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "seq2pocket": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NH7_1NH8_HIS",
        "1YH2_5NGZ_2BG",
        "2QXF_3HL8_BBP",
        "4F91_5URJ_8LS",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "ifsite": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1SUG_1T49_892",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "2HIG_6QU3_JJ5",
        "4F91_5URJ_8LS",
        "5DTI_1N5M_GMN",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
    ],
    "mef_allosite": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "5DTI_1N5M_GMN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "af2bind": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1SUG_1T49_892",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "5DTI_1N5M_GMN",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
}

TIER1_STRICT_L0_CLEAN_TARGETS: dict[str, list[str] | None] = {
    "fpocket": list(_POST2010_TEMPORAL_PROXY_TARGETS),
    "fpocket_drug_score": list(_POST2010_TEMPORAL_PROXY_TARGETS),
    "p2rank": [
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "allopred": [
        "1VQQ_6Q9N_QLN",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "5DTI_1N5M_GMN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "pocketminer": [
        "1B4A_1B4B_ARG",
        "1E2X_1H9G_COA",
        "1NB4_2DXS_JTP",
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YGY_3DC2_SER",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4AVA_4AVB_CMP",
        "4F91_5URJ_8LS",
        "5DTI_1N5M_GMN",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9FSK_9FSJ_TJQ",
        "9SHM_4PCU_SAM",
    ],
    "pesto": ["7PND_7POQ_7WK"],
    "grasp": list(_SCPDB_V2017_STRICT_L0_CLEAN),
    "vn_egnn": list(_SCPDB_V2017_STRICT_L0_CLEAN),
    "kalasanty": list(_SCPDB_V2017_STRICT_L0_CLEAN),
    "puresnet_v1": list(_SCPDB_V2017_STRICT_L0_CLEAN),
    "deeppocket": list(_SCPDB_V2017_STRICT_L0_CLEAN),
    "unisite_3d": ["3V55_7AK1_RJH", "7PZR_7A8P_R4Q"],
    "unisite_1d": ["3V55_7AK1_RJH", "7PZR_7A8P_R4Q"],
    "bindembed21": [
        "1NB4_2DXS_JTP",
        "1VQQ_6Q9N_QLN",
        "1YGY_3DC2_SER",
        "2BTZ_6LIL_EGX",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "8EMS_1EXV_700",
        "9SHM_4PCU_SAM",
    ],
    "deepallo": [
        "4F91_5URJ_8LS",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
    ],
    "cryptobench": ["2QXF_3HL8_BBP", "7PZR_7A8P_R4Q"],
    "seq2pocket_cbs": ["2QXF_3HL8_BBP", "7PZR_7A8P_R4Q"],
    "seq2pocket": ["2QXF_3HL8_BBP", "7PZR_7A8P_R4Q"],
    "ifsite": ["7PND_7POQ_7WK", "7PZR_7A8P_R4Q"],
    "mef_allosite": [
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1YGY_3DC2_SER",
        "2QXF_3HL8_BBP",
        "3V55_7AK1_RJH",
        "3ZCD_3ZOU_6H6",
        "4F91_5URJ_8LS",
        "4M5X_5N9R_8RN",
        "6Y2E_7AGA_LZE",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
    ],
    "af2bind": [
        "1NH7_1NH8_HIS",
        "1VQQ_6Q9N_QLN",
        "1XTT_1VST_GTP",
        "1YH2_5NGZ_2BG",
        "2BTZ_6LIL_EGX",
        "2HIG_6QU3_JJ5",
        "2QXF_3HL8_BBP",
        "5DTI_1N5M_GMN",
        "7DE1_7UXZ_GKP",
        "7PND_7POQ_7WK",
        "7PZR_7A8P_R4Q",
        "9FSK_9FSJ_TJQ",
    ],
}

# Verified SHA-256 checkpoint provenance for all 21 active learned baselines
# (3 Traditional ML + 13 Deep Learning + 5 Learned Hybrid). Enables clean-checkout
# offline CI without requiring local .tools/ml_versions_manifest.json.
VERIFIED_CHECKPOINT_SHA256: dict[str, dict[str, str]] = {
    "fpocket": {
        "fpocket_bin": "a79058e4d727a798212e8deb3a47587b7c9915451b5f70c7b56bd62e15252894",
    },
    "fpocket_drug_score": {
        "fpocket_bin": "a79058e4d727a798212e8deb3a47587b7c9915451b5f70c7b56bd62e15252894",
    },
    "p2rank": {
        "p2rank_2.5.1.tar.gz": "d243f2d9036ac053fefb9407b5fe1c85f4fe077c519fd975ac585e995feab274",
    },
    "pocketminer": {
        "pocketminer.data-00000-of-00001": "6f5ab62b9fb38b54040053ac321f3362d616bae9b31569249a032dbb50890b70",
        "pocketminer.index": "09e36a62a987b14bc49cf7a1fa53fa734f85d85d088777f98c6aca253b47bf46",
    },
    "pesto": {
        "i_v4_1/model.pt": "b16332284675a0c08fc13ddc783255e46b8d9c9f7ab4306b6908e5009b5b2d1a",
    },
    "grasp": {
        "train_full/cv_0/epoch_49": "9aa17c8dca594f44a44a3fe4d0dcef35978fc4454abf229d342c0b6ec63da9fe",
    },
    "vn_egnn": {
        "best_model.ckpt": "56df1ef808c85e686cabb590f4e8b1e952fecfa248ac284c73c817de2c89defd",
        "esm2_t33_650M_UR50D.pt": "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c",
    },
    "unisite_3d": {
        "uniste_3d_all.pth": "7032624ee4fe3d142c367e9b751c6cc6828f3596c71a1d5f062bd9ad29ff6006",
        "esm2_t33_650M_UR50D.pt": "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c",
    },
    "bindembed21": {
        "checkpoint1.pt": "1b94d617e40699950154ab3aee4db779681389c647d5f4115905be070e632996",
        "checkpoint2.pt": "84595f802d12dc6ce809d64ee613b74e98e2f509e7ee57656ae7f17960542ad0",
        "checkpoint3.pt": "aff1e45f4dda3472d8a8c8eb10c3cc70d9b1724818f46d3c1a1628c8b2ae6602",
        "checkpoint4.pt": "7893794089a211a036d84b3170d7ed5d5235e1542d1795c77d5df013fdd56610",
        "checkpoint5.pt": "07298087e4eeeedb8e89478d8a0aedbc9af4b89bc2c4f51b11e5ce746f33bdce",
        "prot_t5_xl_half_uniref50-enc/pytorch_model.bin": "7f51ba885541c7dc569d46b796af57cc7a2ba7945107dced4f19d1b5ec091157",
    },
    "cryptobench": {
        "best_trained/saved_model.pb": "7e21232169b9a66fd17f7fafdf533dc1d7c5d05a022cacba842e91ae2fb15a6e",
        "best_trained/variables/variables.data-00000-of-00001": "a004b4f7fd928caaf0efbadd7f0197a077fd51119115d5dd238481713f47ff02",
        "best_trained/variables/variables.index": "f37c8b7d24ff47ad74a37a9cbf0cee218ace5d03ad66450583017624a4f897cb",
        "esm2_t36_3B_UR50D/pytorch_model.bin.index.json": "6b5790c484bc87e377dee81542cce94cf333a5d68fc02a6167b81b36aef612e0",
        "esm2_t36_3B_UR50D_snapshot_commit": "476b639933c8baad5ad09a60ac1a87f987b656fc",
    },
    "unisite_1d": {
        "uniste_1d_all.pth": "b6e45aaa1d7856a46e74e4146ad39d968feb53f0c4b500c905f59f969eaac80e",
        "esm2_t33_650M_UR50D.pt": "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c",
    },
    "seq2pocket": {
        "gbs-model-650M.pt": "68ea770bc55a32003eb5ee4a54b28e3db58942a7f709aa1aa09892b36f7b3e00",
        "smoother-650M.pt": "647decfe7f559868f57e8f0fc11b034c68ffd484fe0c314f15ca7e1df61bf31a",
        "esm2_t33_650M_UR50D.pt": "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c",
    },
    "seq2pocket_cbs": {
        "cbs-model-650M.pt": "485460245109faa2fca4706f42d1b3743c65542ca3d6a63a6eed4dbc0015b0f0",
        "smoother-650M.pt": "647decfe7f559868f57e8f0fc11b034c68ffd484fe0c314f15ca7e1df61bf31a",
        "esm2_t33_650M_UR50D.pt": "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c",
    },
    "af2bind": {
        "attempt_7_2k_lam0-03.zip": "c4e063047d7974e24a087dcbc1a72091b9435f42e20e4feab6e45f1a43983144",
        "attempt_8_2k_lam0-03.zip": "5da0f9bcecd1922eda40c24b3253351cef83cff92d43c4f3dff11bf5e3c03978",
        "params_model_1_ptm.npz": "5e564f79af5bcd54ccef6e2a6bb0ff01015d01650ebc41d4575e35f0de9ecc84",
    },
    "kalasanty": {
        "model_scpdb2017.hdf": "abed128aa6a31ee220387d5838c3792fba369fdfc98c57b92762724a5286be17",
    },
    "puresnet_v1": {
        "whole_trained_model1.hdf": "63f3f3321ab6fe58d824518185b821380ee2674369209d025c52489f29c18466",
    },
    "allopred": {
        "svm_model.txt": "43df7296eaf4a5a9dec6befd769f2f32d8297045e0ece233f734b6fbd7a44bdc",
        "svm_classify_arm64": "636a7add102ebb37dda08b2fb7259db108a99b334169eb34ea6cce2c7029abe7",
    },
    "deeppocket": {
        "first_model_fold1_best_test_auc_85001.pth.tar": "d166c8a36b2475297193dbe31e5a88ff9b853e343281ef21df537029ba053f9a",
        "seg0_best_test_IOU_91.pth.tar": "aa6d29beda70e79b39504c3bdaf5b42380e9c1e5bc6b0557cb81e9075243faee",
    },
    "mef_allosite": {
        "provided_0_adaboosting": "83c8982d7f446ffc639a70df872795a30fecfb87579a44679c639dafd59e1f64",
        "provided_0_gradient_boosting": "2def4f0049cdd9ff624a4b317e79d975321d69855e39292cffc67946ad094735",
        "provided_0_gradient_boruta": "11e2d057728f66adb3739fa100159204f45b53738f4c256bd27f02d58ce0ba2b",
        "provided_0_random_boruta": "7ac59e4708d9afc3adb84ee12eff37435768318d9065cd60e0f1508f848307c9",
        "provided_1_adaboosting": "c1ec07402b858e98e02eba53f64c387d03b709b1e7fbecd1f3aa47bf0fd71dd2",
        "provided_1_gradient_boosting": "03a1f73859be9e872e05cd0ab06009dbca9ba416f115fdf1dae810f88efbf27b",
        "provided_1_gradient_boruta": "79b0eedf7989dbbd019f294ebcf97f0404ae43f9549025ffeab3730697a14e61",
        "provided_1_random_boruta": "89e255589aaa444a4a2ed3860a80afe77444f83dda796a6e6fab1664dc58e864",
        "provided_2_adaboosting": "260e4d70ffe8579ab7fef24d0edf57a52ee48bcbde8edcd08cfb756181888468",
        "provided_2_gradient_boosting": "d3f1b0f34af56d2f1b81e549e48b021588fc69825a82b318e22f87d6e2fce089",
        "provided_2_gradient_boruta": "c2fa8788a2bc08aed2bca457a19c8920aa392b2bcc3dd1f5448846d9841da732",
        "provided_2_random_boruta": "f1a5fb30387c30cd2997c9369d3f73dbdb607fd06e1aed161bf62f8bd2630c84",
    },
    "deepallo": {
        "prot-bert-deepallo-mtl.bin": "0538eb1cce014a86c7880135aad9b097454592d0db62f3f0e144973f3c588ce5",
        "automl/predictor.pkl": "01501f3537480b5c75811d42310602d79922b1ed2baf76abaf89b63a2aceb6e0",
        "prot_bert_bfd/pytorch_model.bin": "89a5b439bde4df5e6b09a7e568066a66eabacb69cbca6cbae59e98f9756db804",
    },
    "ifsite": {
        "esm_if1_gvp4_t16_142M_UR50.pt": "be4ba36edec22a9bfaa4946ff6b2815f1f19d8a3d7e0eada8b796d5a0eae9fd4",
        "lgbm_if1_0.pkl": "9fe6227ba9ffb032b02ca7129400231d989dbb9f1e5481da87bde01fd6ce9913",
        "lgbm_if1_39.pkl": "bec97a0feb9eef00aaf2851b7547c397f0cd481ecf6b09a76f50f75c1653e9c2",
        "lgbm_if1_all40_combined_sha256": "7e28718fca16d14d138479113229006c58e5e82b830a050c49eb36fd352a19d7",
    },
}

# Standard + common modified PDB 3-letter -> 1-letter amino acid map
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    # Modified / ambiguous residues mapped per ProtT5 / DeepAllo / ESM conventions
    "MSE": "M",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "CSO": "C",
    "CME": "C",
    "YCM": "C",
    "KCX": "K",
    "LLP": "K",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
}

_RARE_TO_X: set[str] = {"U", "Z", "O", "B"}


def three_to_one(comp: str, *, replace_rare_with_x: bool = True) -> str:
    """Convert a 3-letter residue code to a single-letter amino acid code."""
    aa = THREE_TO_ONE.get(comp.strip().upper(), "X")
    if replace_rare_with_x and aa in _RARE_TO_X:
        return "X"
    return aa


def extract_canonical_chain_sequences(
    structure: CleanedStructure,
    *,
    replace_rare_with_x: bool = True,
) -> list[dict[str, Any]]:
    """Group residues by chain in canonical ``(chain, auth_seq_id, ins_code, key)`` order.

    Returns a deterministic list of chain records:
    ``[{"chain": str, "sequence": str, "orig_indices": list[int]}]``.
    Sorting by ``(auth_seq_id, ins_code, key)`` makes sequence extraction strictly
    invariant to arbitrary residue-order permutations in ``structure``.
    """
    by_chain: dict[str, list[tuple[int, str, str, int, str]]] = {}
    for idx, res in enumerate(structure.residues):
        by_chain.setdefault(res.chain, []).append(
            (res.auth_seq_id, res.ins_code, res.key, idx, res.comp)
        )

    chains_out: list[dict[str, Any]] = []
    for chain_id in sorted(by_chain):
        ordered = sorted(by_chain[chain_id], key=lambda item: (item[0], item[1], item[2]))
        seq = "".join(
            three_to_one(comp, replace_rare_with_x=replace_rare_with_x)
            for _, _, _, _, comp in ordered
        )
        orig_indices = [idx for _, _, _, idx, _ in ordered]
        chains_out.append(
            {
                "chain": chain_id,
                "sequence": seq,
                "orig_indices": orig_indices,
            }
        )
    return chains_out


def get_leakage_clean_targets(solver_name: str) -> list[str] | None:
    """Return a copy of the audited v1.2 ``tier1_dev`` L2/L3-clean target list (or ``None``)."""
    targets = TIER1_LEAKAGE_CLEAN_TARGETS.get(solver_name)
    return list(targets) if targets is not None else None


def get_strict_l0_clean_targets(solver_name: str) -> list[str] | None:
    """Return a copy of the audited v1.2 ``tier1_dev`` Strict-L0 (L1-homolog-clean) target list."""
    targets = TIER1_STRICT_L0_CLEAN_TARGETS.get(solver_name)
    return list(targets) if targets is not None else None


def load_ml_manifest(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``.tools/ml_versions_manifest.json`` with a graceful empty fallback for offline CI."""
    path = (
        Path(manifest_path)
        if manifest_path is not None
        else tools_root() / "ml_versions_manifest.json"
    )
    if not path.exists() or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_model_checkpoint_sha256(model_key: str) -> dict[str, str]:
    """Return recorded checkpoint SHA-256 digests for ``model_key`` from manifest or verified table."""
    manifest = load_ml_manifest()
    models = manifest.get("models", {})
    if isinstance(models, dict):
        entry = models.get(model_key)
        if not isinstance(entry, dict):
            entry = models.get(model_key.replace("_", ""), {})
        if isinstance(entry, dict):
            digests = entry.get("checkpoint_sha256", {})
            if isinstance(digests, dict) and digests:
                return {str(k): str(v) for k, v in digests.items()}
    fallback = VERIFIED_CHECKPOINT_SHA256.get(model_key, {})
    return dict(fallback)


def ml_env_python(env_name: str) -> Path:
    """Resolve the isolated Python executable ``.tools/envs/<env_name>/bin/python``."""
    return tools_root() / "envs" / env_name / "bin" / "python"


def ml_tool_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to ``.tools/`` (e.g. ``p2rank/p2rank_2.5.1/prank``)."""
    return tools_root() / Path(rel_path)


def ml_cache_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return subprocess environment with shared ML caches and safe single-thread OpenMP settings."""
    t_root = tools_root()
    env = os.environ.copy()
    env["HF_HOME"] = str(t_root / "models" / "hf_cache")
    env["TORCH_HOME"] = str(t_root / "models" / "torch_cache")
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)
    return env


def run_python_worker(
    python_exe: Path,
    script_source: str,
    payload: dict[str, Any],
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float | None = None,
    prefix: str = "learned_worker_",
) -> dict[str, Any]:
    """Run an isolated worker script in ``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir``."""
    if not python_exe.exists():
        raise FileNotFoundError(
            f"Isolated ML Python environment not found at {python_exe}. "
            "Provision .tools/envs/ before running real ML inference."
        )
    env = ml_cache_env(extra_env)
    effective_timeout = resolve_solver_timeout_sec(timeout)
    with tempfile.TemporaryDirectory(prefix=prefix) as tmpdir:
        tmp = Path(tmpdir)
        script_path = tmp / "worker.py"
        in_path = tmp / "input.json"
        out_path = tmp / "output.json"
        script_path.write_text(script_source, encoding="utf-8")
        in_path.write_text(json.dumps(payload), encoding="utf-8")

        proc = subprocess.run(
            [str(python_exe), str(script_path), str(in_path), str(out_path)],
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=effective_timeout,
            start_new_session=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-1000:]
            raise RuntimeError(
                f"Worker {python_exe.parent.parent.name} exited with status {proc.returncode}: {detail}"
            )
        if not out_path.exists():
            raise RuntimeError(f"Worker completed without producing {out_path.name}")
        return json.loads(out_path.read_text(encoding="utf-8"))


def _extract_aligned_scores(
    structure: CleanedStructure,
    result: SolverOutput | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Normalize a callable's return value (``SolverOutput`` or array) to ``float64`` scores."""
    if isinstance(result, SolverOutput):
        expected_keys = [r.key for r in structure.residues]
        if result.residue_keys == expected_keys:
            return np.asarray(result.residue_scores, dtype=np.float64)
        key_to_idx = {k: i for i, k in enumerate(result.residue_keys)}
        return np.asarray(
            [result.residue_scores[key_to_idx[k]] for k in expected_keys],
            dtype=np.float64,
        )
    return np.asarray(result, dtype=np.float64).ravel()


def measure_raw_vs_canonical_se3_drift(
    raw_fn: Callable[[CleanedStructure], SolverOutput | Sequence[float] | np.ndarray],
    canonical_fn: Callable[[CleanedStructure], SolverOutput | Sequence[float] | np.ndarray],
    structure: CleanedStructure,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure both raw native and canonicalized SE(3)+permutation max score drift for Day-1 fidelity."""
    xform_struct, _perm, inv_perm = apply_se3_permutation(structure, seed=seed)

    raw_orig = _extract_aligned_scores(structure, raw_fn(structure))
    raw_xform = _extract_aligned_scores(xform_struct, raw_fn(xform_struct))[inv_perm]
    raw_drift = float(np.max(np.abs(raw_xform - raw_orig))) if raw_orig.size > 0 else 0.0

    canon_orig = _extract_aligned_scores(structure, canonical_fn(structure))
    canon_xform = _extract_aligned_scores(xform_struct, canonical_fn(xform_struct))[inv_perm]
    canon_drift = float(np.max(np.abs(canon_xform - canon_orig))) if canon_orig.size > 0 else 0.0

    orig_diff = float(np.max(np.abs(canon_orig - raw_orig))) if raw_orig.size > 0 else 0.0
    return {
        "pdb_id": structure.pdb_id,
        "seed": int(seed),
        "raw_native_se3_drift": raw_drift,
        "canonicalized_se3_drift": canon_drift,
        "raw_passed": bool(math.isfinite(raw_drift) and raw_drift <= 1e-6),
        "canonical_passed": bool(math.isfinite(canon_drift) and canon_drift <= 1e-6),
        "raw_vs_canonical_orig_diff": orig_diff,
    }


__all__ = [
    "DEFAULT_SOLVER_TIMEOUT_SEC",
    "REPO_ROOT",
    "THREE_TO_ONE",
    "TIER1_LEAKAGE_CLEAN_TARGETS",
    "TIER1_STRICT_L0_CLEAN_TARGETS",
    "UNISITE_EMBED_SEQ_SNIPPET",
    "VERIFIED_CHECKPOINT_SHA256",
    "apply_se3_permutation",
    "biophys_python_path",
    "build_pdb_residue_lookup",
    "canonical_permutation",
    "canonicalize_se3_structure",
    "degrade_structure_to_r3",
    "extract_canonical_chain_sequences",
    "get_leakage_clean_targets",
    "get_model_checkpoint_sha256",
    "get_strict_l0_clean_targets",
    "load_ml_manifest",
    "measure_raw_vs_canonical_se3_drift",
    "ml_cache_env",
    "ml_env_python",
    "ml_tool_path",
    "resolve_orthosteric_indices",
    "resolve_solver_timeout_sec",
    "resolve_tool",
    "run_python_worker",
    "structure_coord_hash",
    "three_to_one",
    "write_cleaned_pdb",
]
