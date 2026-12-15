"""3D Geometric Deep Learning allosteric & binding-site discovery solvers.

Implements five Track B 3D geometric deep learning solvers under the
canonical ``AllostericSolver`` contract:

1. ``PocketMinerSolver`` (``pocketminer``): GVP-GNN cryptic pocket opening predictor
   (Meller et al., *Nat. Commun.* 2023) running in ``.tools/envs/ml_tf2`` with the
   exact ``models/pocketminer`` checkpoint (177/177 variables restored). Requires
   backbone/heavy-atom geometry (``r3_policy="unsupported"``; Tier R3 Cα-only
   structures are rejected cleanly because backbone ``N/C/O`` frames are required).
2. ``PeSToSolver`` (``pesto``): Parameter-free Geometric Transformer (Krapp et al.,
   *Nat. Commun.* 2023) running in ``.tools/envs/ml_torch`` with ``i_v4_1/model.pt``,
   extracting channel 3 (``ligand``) per-residue interface probabilities after
   sigmoid. Requires all-atom heavy coordinates (R1/R2); rejects R3 Cα-only inputs
   faithfully per upstream ``filter_non_atomic_subunits``.
3. ``GrASPSolver`` (``grasp``): GATv2 surface-graph ligandability predictor (Smith et
   al., *J. Chem. Inf. Model.* 2024) running in ``.tools/envs/ml_torch`` with
   ``train_full/.../cv_0/epoch_49`` and compiled ``arm64`` Cython distance kernel,
   mapping surface-atom binding probabilities to per-residue scores via max over
   residue heavy atoms (buried atoms = 0.0 per upstream ``color_pdb.py``). Requires
   all-atom heavy coordinates (R1/R2).
4. ``VNEGNNSolver`` (``vn_egnn``): Virtual-Node Equivariant GNN (Sestak et al.,
   *ICML* 2024) running in ``.tools/envs/ml_torch`` with ``best_model.ckpt``
   (235/235 strict=True) and ``esm2_t33_650M_UR50D`` per-chain embeddings, applying
   the critical ``pos / 5.0`` coordinate scaling from ``src/wrappers/bindingsites.py``.
   Natively compatible with R3 Cα-only structures.

Every external subprocess runs strictly inside ``tempfile.TemporaryDirectory()``
with ``cwd=tmpdir`` so zero scratch files leak into the repository.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery._learned_shared import (
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    resolve_solver_timeout_sec,
    write_cleaned_pdb,
)
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from evalpipe.hygiene import AA3_TO_1, CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

# Exact PocketMiner amino-acid lookup from .tools/repos/pocketminer/src/validate_performance_on_xtals.py
POCKETMINER_AA_LOOKUP: dict[str, int] = {
    "C": 4,
    "D": 3,
    "S": 15,
    "Q": 5,
    "K": 11,
    "I": 9,
    "P": 14,
    "T": 16,
    "F": 13,
    "A": 0,
    "G": 7,
    "H": 8,
    "E": 6,
    "L": 10,
    "R": 1,
    "W": 17,
    "V": 19,
    "N": 2,
    "Y": 18,
    "M": 12,
}

# PeSTo output channel mapping from .tools/repos/PeSTo/model/config.py lines 15-21
PESTO_CHANNELS: tuple[str, ...] = ("protein", "dna_rna", "ion", "ligand", "lipid")
PESTO_LIGAND_CHANNEL: int = 3

# GrASP default checkpoint from .tools/repos/GrASP/infer_test_set.py line 72
GRASP_DEFAULT_CHECKPOINT_REL: str = (
    "train_full/trained_model_s_train_full_ag_multi_1680643832.8660116/cv_0/epoch_49"
)

# VN-EGNN coordinate scaling factor from .tools/repos/vnegnn/src/wrappers/bindingsites.py
VNEGNN_SCALING_FACTOR: float = 5.0
VNEGNN_NUM_GLOBAL_NODES: int = 8
VNEGNN_NEIGH_DIST_CUTOFF: float = 10.0
VNEGNN_MAX_NEIGHBOURS: int = 10


# ---------------------------------------------------------------------------
# Pure-Python / NumPy helpers (offline-testable in CI)
# ---------------------------------------------------------------------------


def canonical_residue_order(structure: CleanedStructure) -> list[int]:
    """Return deterministic residue indices ordered by ``(chain, auth_seq_id, ins_code, key)``."""
    return sorted(
        range(len(structure.residues)),
        key=lambda i: (
            structure.residues[i].chain,
            structure.residues[i].auth_seq_id,
            structure.residues[i].ins_code,
            structure.residues[i].key,
        ),
    )


def build_pocketminer_backbone_tensors(
    structure: CleanedStructure,
    *,
    canonical_order: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build PocketMiner ``(X_nm, S, mask, ordered_indices)`` directly from ``CleanedStructure``.

    PocketMiner's ``md.load`` inputs are in **nanometers** (Angstroms / 10.0) with
    shape ``(1, L, 4, 3)`` for ``[N, CA, C, O]``. When a residue is missing N, C, or O
    (including R3 Cα-only structures), missing backbone coordinates are set to that
    residue's Cα coordinate so ``StructuralFeatures``'s ``divide_no_nan`` yields
    finite zero-norm orientation/sidechain vectors without NaNs or shape errors.
    """
    n = len(structure.residues)
    if n == 0:
        return (
            np.zeros((1, 0, 4, 3), dtype=np.float32),
            np.zeros((1, 0), dtype=np.int32),
            np.zeros((1, 0), dtype=np.float32),
            [],
        )

    order = canonical_residue_order(structure) if canonical_order else list(range(n))
    x_nm = np.zeros((1, n, 4, 3), dtype=np.float32)
    seq_ids = np.zeros((1, n), dtype=np.int32)
    mask = np.ones((1, n), dtype=np.float32)

    for pos, orig_idx in enumerate(order):
        res = structure.residues[orig_idx]
        aa1 = AA3_TO_1.get(res.comp.strip().upper(), "A")
        seq_ids[0, pos] = POCKETMINER_AA_LOOKUP.get(aa1, 0)

        atom_map: dict[str, np.ndarray] = {}
        for atom_name, _elem, xyz in structure.heavy_atoms_by_idx[orig_idx]:
            name_u = atom_name.strip().upper()
            if name_u in ("N", "CA", "C", "O") and name_u not in atom_map:
                atom_map[name_u] = np.asarray(xyz, dtype=np.float64)

        ca_xyz = atom_map.get("CA", np.asarray(structure.ca_coords[orig_idx], dtype=np.float64))
        for atom_slot, atom_name in enumerate(("N", "CA", "C", "O")):
            xyz = atom_map.get(atom_name, ca_xyz)
            # PocketMiner was trained on mdtraj .xyz coordinates in nanometers (1 nm = 10 A)
            x_nm[0, pos, atom_slot, :] = (xyz / 10.0).astype(np.float32)

    return x_nm, seq_ids, mask, order


def extract_pesto_ligand_scores(
    probs: np.ndarray,
    expected_n_residues: int,
    *,
    channel: int = PESTO_LIGAND_CHANNEL,
) -> np.ndarray:
    """Validate PeSTo ``[N_res(+1), 5]`` probability output, strip any trailing sink, and extract ``channel``."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] <= channel:
        raise ValueError(
            f"Unexpected PeSTo output shape {arr.shape}; expected (N_res, 5) with channel={channel}."
        )
    if arr.shape[0] == expected_n_residues + 1:
        arr = arr[:expected_n_residues]
    elif arr.shape[0] != expected_n_residues:
        raise ValueError(
            f"PeSTo residue count mismatch: got {arr.shape[0]} rows, expected {expected_n_residues}."
        )
    scores = np.asarray(arr[:, channel], dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("PeSTo produced non-finite probability values.")
    return scores


def aggregate_grasp_surface_probs_to_residues(
    atom_coords: np.ndarray,
    surf_atom_indices: np.ndarray,
    surf_probs_pos: np.ndarray,
    structure: CleanedStructure,
    *,
    coord_tol_angstrom: float = 0.25,
) -> np.ndarray:
    """Map GrASP surface-atom binding probabilities to per-residue scores via max over residue atoms.

    Matches GrASP heavy-atom coordinates (from OpenBabel MOL2) back to
    ``structure.heavy_atoms_by_idx`` via nearest-neighbor 3D coordinates so multi-chain
    structures (where MOL2 drops chain IDs) map bijectively with zero ambiguity.
    Buried atoms receive probability ``0.0`` per upstream ``GrASP/color_pdb.py``.
    """
    n_res = len(structure.residues)
    if n_res == 0:
        return np.zeros(0, dtype=np.float64)

    n_atoms = int(atom_coords.shape[0])
    all_atom_probs = np.zeros(n_atoms, dtype=np.float64)
    idx_arr = np.asarray(surf_atom_indices, dtype=np.int64).ravel()
    prob_arr = np.asarray(surf_probs_pos, dtype=np.float64).ravel()
    if idx_arr.size != prob_arr.size:
        raise ValueError(
            f"GrASP surface index/prob length mismatch: {idx_arr.size} vs {prob_arr.size}."
        )
    if idx_arr.size > 0:
        if np.any(idx_arr < 0) or np.any(idx_arr >= n_atoms):
            raise ValueError(
                f"GrASP surface atom indices out of bounds for n_atoms={n_atoms}."
            )
        all_atom_probs[idx_arr] = prob_arr

    # Build reference heavy-atom coordinate table from CleanedStructure
    ref_coords_list: list[np.ndarray] = []
    ref_res_idx_list: list[int] = []
    for res_idx, atoms in enumerate(structure.heavy_atoms_by_idx):
        for _aname, _elem, xyz in atoms:
            ref_coords_list.append(np.asarray(xyz, dtype=np.float64))
            ref_res_idx_list.append(res_idx)

    if not ref_coords_list:
        return np.zeros(n_res, dtype=np.float64)

    from scipy.spatial import cKDTree

    ref_coords = np.vstack(ref_coords_list)
    ref_res_idx = np.asarray(ref_res_idx_list, dtype=np.int64)
    tree = cKDTree(ref_coords)
    dists, nn_idx = tree.query(np.asarray(atom_coords, dtype=np.float64), k=1)

    res_scores = np.zeros(n_res, dtype=np.float64)
    for atom_i in range(n_atoms):
        if float(dists[atom_i]) <= coord_tol_angstrom:
            r_idx = int(ref_res_idx[int(nn_idx[atom_i])])
            val = float(all_atom_probs[atom_i])
            if math.isfinite(val) and val > res_scores[r_idx]:
                res_scores[r_idx] = val

    return res_scores


def group_chains_for_vnegnn(
    structure: CleanedStructure,
    *,
    canonical_order: bool = True,
) -> tuple[list[tuple[str, str, list[int]]], np.ndarray, list[int]]:
    """Group residues by chain for per-chain ESM2 embedding and extract Cα coordinates.

    Matches ``vnegnn/scripts/generate_esm_embeddings.py``, which embeds each chain
    separately through ESM2-650M (skipping BOS/EOS) and concatenates in chain order.
    """
    n = len(structure.residues)
    order = canonical_residue_order(structure) if canonical_order else list(range(n))

    chains: list[tuple[str, str, list[int]]] = []
    current_chain: str | None = None
    current_seq: list[str] = []
    current_indices: list[int] = []

    for orig_idx in order:
        res = structure.residues[orig_idx]
        aa1 = AA3_TO_1.get(res.comp.strip().upper(), "X")
        if current_chain is None or res.chain != current_chain:
            if current_chain is not None:
                chains.append((current_chain, "".join(current_seq), current_indices))
            current_chain = res.chain
            current_seq = [aa1]
            current_indices = [orig_idx]
        else:
            current_seq.append(aa1)
            current_indices.append(orig_idx)

    if current_chain is not None:
        chains.append((current_chain, "".join(current_seq), current_indices))

    ca_coords = np.asarray(
        [structure.ca_coords[i] for i in order],
        dtype=np.float32,
    )
    return chains, ca_coords, order


def _write_raw_order_pdb(
    structure: CleanedStructure,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Write PDB preserving the exact input ``structure.residues`` order & raw coordinates.

    Used ONLY when ``canonicalize_se3=False`` so Day-1 adversarial tests can measure
    true raw native SE(3)+permutation drift before canonicalization.
    """
    lines: list[str] = []
    residue_map: list[dict[str, Any]] = []
    atom_serial = 1
    chain_pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"
    unique_chains = list(dict.fromkeys(r.chain for r in structure.residues))
    chain_map: dict[str, str] = {}
    used: set[str] = set()
    for ch in unique_chains:
        if len(ch) == 1 and ch in chain_pool and ch not in used:
            chain_map[ch] = ch
            used.add(ch)
    pool_iter = (c for c in chain_pool if c not in used)
    for ch in unique_chains:
        if ch not in chain_map:
            chain_map[ch] = next(pool_iter)

    for orig_idx, res in enumerate(structure.residues):
        pdb_chain = chain_map[res.chain]
        comp = res.comp.strip().upper()[:3]
        resseq = res.auth_seq_id if -999 <= res.auth_seq_id <= 9999 else (orig_idx + 1)
        icode_clean = res.ins_code[:1] if res.ins_code else ""
        icode_char = icode_clean if icode_clean else " "

        atoms = list(structure.heavy_atoms_by_idx[orig_idx])
        if not atoms:
            atoms = [("CA", "C", np.asarray(structure.ca_coords[orig_idx], dtype=np.float64))]

        for atom_name, elem, xyz in atoms:
            aname_clean = atom_name.strip().upper()[:4]
            el_clean = (elem.strip().upper() or aname_clean[:1])[:2]
            if comp == "MET" and aname_clean == "SE":
                aname_clean = "SD"
                el_clean = "S"
            atom_field = f"{aname_clean:<4s}" if (len(aname_clean) == 4 or len(el_clean) == 2) else f" {aname_clean:<3s}"
            x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
            lines.append(
                f"ATOM  {atom_serial % 100000:5d} {atom_field} {comp:>3s} {pdb_chain:1s}"
                f"{resseq:4d}{icode_char:1s}   {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                f"          {el_clean:>2s}  "
            )
            atom_serial += 1

        residue_map.append(
            {
                "pdb_chain": pdb_chain,
                "resseq": resseq,
                "icode": icode_clean,
                "idx": orig_idx,
                "key": res.key,
                "comp": comp,
            }
        )
    lines.append("END")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return residue_map


def _is_ca_only_structure(structure: CleanedStructure) -> bool:
    """Return True if ``structure`` is R3 Cα-only or has <= 1 heavy atom per residue."""
    if structure.resolution_tier == ResolutionTier.R3:
        return True
    if not structure.residues:
        return False
    total_atoms = sum(len(atoms) for atoms in structure.heavy_atoms_by_idx)
    return total_atoms <= len(structure.residues)


def _run_subprocess_script(
    python_exe: Path,
    script_source: str,
    tmpdir: Path,
    *,
    env: Mapping[str, str],
    timeout: float | None = None,
    label: str,
) -> subprocess.CompletedProcess[str]:
    """Write ``script_source`` inside ``tmpdir`` and run it with ``cwd=tmpdir``."""
    if not python_exe.exists():
        raise FileNotFoundError(
            f"{label} Python environment not found at {python_exe}. "
            "Provision .tools/envs/ before running real-model inference."
        )
    script_path = tmpdir / f"run_{label}.py"
    script_path.write_text(script_source, encoding="utf-8")
    proc = subprocess.run(
        [str(python_exe), str(script_path)],
        cwd=str(tmpdir),
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=resolve_solver_timeout_sec(timeout),
        start_new_session=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[-1200:]
        raise RuntimeError(f"{label} subprocess failed (rc={proc.returncode}): {detail}")
    return proc


# ---------------------------------------------------------------------------
# Subprocess worker script templates
# ---------------------------------------------------------------------------

_POCKETMINER_WORKER_SCRIPT = r"""
import json
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
sys.path.insert(0, cfg["repo_src"])

import numpy as np
import tensorflow as tf
from models import MQAModel

data = np.load("inputs.npz")
X = data["X"].astype(np.float32)
S = data["S"].astype(np.int32)
mask = data["mask"].astype(np.float32)

model = MQAModel(
    node_features=(8, 50),
    edge_features=(1, 32),
    hidden_dim=(16, 100),
    num_layers=4,
    dropout=0.1,
)
ckpt = tf.train.Checkpoint(model=model)
ckpt.restore(cfg["nn_path"]).expect_partial()

preds = model(X, S, mask, train=False, res_level=True)
preds_np = np.asarray(preds.numpy(), dtype=np.float64).reshape(-1)
np.save("preds.npy", preds_np)
"""

_PESTO_WORKER_SCRIPT = r"""
import json
import sys
from pathlib import Path

import numpy as np
np.object = object  # NumPy 1.26 compatibility for upstream PeSTo src/structure.py

cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
repo_root = cfg["repo_root"]
save_dir = cfg["save_dir"]
sys.path.insert(0, repo_root)
sys.path.insert(0, save_dir)

import torch as pt
pt.set_num_threads(1)

from config import config_model
from model import Model
from src.data_encoding import encode_features, encode_structure, extract_topology
from src.dataset import collate_batch_features
from src.structure import (
    clean_structure,
    concatenate_chains,
    filter_non_atomic_subunits,
    remove_duplicate_tagged_subunits,
    split_by_chain,
    tag_hetatm_chains,
)
from src.structure_io import read_pdb

raw_struct = read_pdb(cfg["pdb_path"])

# Track original (chain, resid, icode) per atom BEFORE clean_structure renumbers resids
m_wat = raw_struct["resname"] == "HOH"
m_h = raw_struct["element"] == "H"
m_d = raw_struct["element"] == "D"
m_hwat = raw_struct["resname"] == "DOD"
keep_mask = (~m_wat) & (~m_h) & (~m_d) & (~m_hwat)

orig_chain = raw_struct["chain_name"][keep_mask]
orig_resid = raw_struct["resid"][keep_mask]
orig_icode = raw_struct["icode"][keep_mask]

cleaned = clean_structure(raw_struct)
# Attach original residue identity arrays so split/concatenate preserves exact bijective mapping
cleaned["orig_chain"] = orig_chain
cleaned["orig_resid"] = orig_resid
cleaned["orig_icode"] = orig_icode

cleaned = tag_hetatm_chains(cleaned)
subunits = split_by_chain(cleaned)
subunits = filter_non_atomic_subunits(subunits)
subunits = remove_duplicate_tagged_subunits(subunits)

if not subunits:
    raise RuntimeError(
        "PeSTo filter_non_atomic_subunits removed all subunits (requires all-atom heavy coordinates)."
    )

structure = concatenate_chains(subunits)

# Map each unique PeSTo resid (sorted ascending, matching pt.unique in encode_structure) to original key
unique_resids = np.unique(structure["resid"])
resid_keys = []
for ur in unique_resids:
    first_idx = int(np.flatnonzero(structure["resid"] == ur)[0])
    ch_val = str(structure["orig_chain"][first_idx]).split(":")[0].strip()
    rs_val = int(structure["orig_resid"][first_idx])
    ic_raw = structure["orig_icode"][first_idx]
    ic_val = "" if str(ic_raw).strip() in ("", "?", ".") else str(ic_raw).strip()
    resid_keys.append([ch_val, rs_val, ic_val])

X, M = encode_structure(structure)
q = encode_features(structure)[0]
ids_topk, _, _, _, _ = extract_topology(X, 64)
X, ids_topk, q, M = collate_batch_features([[X, ids_topk, q, M]])

model = Model(config_model)
state = pt.load(cfg["model_path"], map_location=pt.device("cpu"), weights_only=False)
model.load_state_dict(state)
model.eval()

with pt.no_grad():
    z = model(X, ids_topk, q, M.float())
    probs = pt.sigmoid(z).cpu().numpy().astype(np.float64)

np.save("probs.npy", probs)
Path("resid_keys.json").write_text(json.dumps(resid_keys), encoding="utf-8")
"""

_GRASP_WORKER_SCRIPT = r"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
repo_root = cfg["repo_root"]
sys.path.insert(0, repo_root)

import networkx as nx
if not hasattr(nx.convert_matrix, "from_scipy_sparse_matrix"):
    nx.convert_matrix.from_scipy_sparse_matrix = nx.convert_matrix.from_scipy_sparse_array

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from parse_files import convert_to_mol2
from featurize_protein import process_system
from GASP_dataset import GASPData
from utils import initialize_model

work_dir = Path(".").resolve()
mol2_root = work_dir / "mol2_work"
mol2_root.mkdir(parents=True, exist_ok=True)
data_dir = work_dir / "gasp_data"
(data_dir / "raw").mkdir(parents=True, exist_ok=True)
(data_dir / "mol2").mkdir(parents=True, exist_ok=True)

# Step 1: Convert PDB -> MOL2 with OpenBabel hydrogen addition (exact parse_files.py)
convert_to_mol2(
    cfg["pdb_path"],
    "target",
    str(mol2_root) + "/",
    addH=True,
    in_format="pdb",
    out_name="protein",
    parse_prot=True,
)

# Deterministic H-dihedral canonicalization when canonicalize_se3=True:
# OpenBabel's OBAtom::GetNewBondVector uses OBRandom::TimeSeed() on a tiny subset of
# terminal groups (e.g. 1 of 263 residues / 3 of 1,984 H atoms on 1BTL, 0 on 3CHY),
# causing ~0.01-0.06 stochastic SASA/prob drift even on identical PDBs.
# IMPORTANT:
# 1. NEVER call OpenBabel WriteFile(mol2) on a re-read MOL2 (corrupts C.ar -> C.3).
# 2. Run a second PDB->MOL2 probe pass and identify ONLY the H atoms whose coordinates
#    actually differ (> 1e-4 A) between two identical PDB->MOL2 passes, leaving 99.8%+
#    of OpenBabel H atoms and 100% of heavy atoms, SYBYL types, and bonds untouched!
if cfg.get("canonicalize_se3", True):
    import openbabel as _ob

    mol2_path = mol2_root / "target" / "protein.mol2"
    convert_to_mol2(
        cfg["pdb_path"],
        "probe",
        str(mol2_root) + "/",
        addH=True,
        in_format="pdb",
        out_name="protein",
        parse_prot=True,
    )
    probe_mol2_path = mol2_root / "probe" / "protein.mol2"

    def _parse_mol2_atom_coords(_path):
        _coords = {}
        _in_atoms = False
        for _ln in _path.read_text(encoding="utf-8").splitlines():
            _st = _ln.strip()
            if _st.startswith("@<TRIPOS>"):
                _in_atoms = _st == "@<TRIPOS>ATOM"
                continue
            if _in_atoms and _st:
                _p = _ln.split()
                if len(_p) >= 6 and _p[0].isdigit():
                    _coords[int(_p[0])] = np.array(
                        [float(_p[2]), float(_p[3]), float(_p[4])], dtype=np.float64
                    )
        return _coords

    _c1 = _parse_mol2_atom_coords(mol2_path)
    _c2 = _parse_mol2_atom_coords(probe_mol2_path)
    _stochastic_h_ids = {
        _aid
        for _aid, _xyz1 in _c1.items()
        if _aid in _c2 and float(np.linalg.norm(_xyz1 - _c2[_aid])) > 1e-4
    }

    _h_coord_overrides = {}
    if _stochastic_h_ids:
        _conv = _ob.OBConversion()
        _conv.SetInFormat("mol2")
        _mol = _ob.OBMol()
        _conv.ReadFile(_mol, str(mol2_path))

        _stochastic_parents = set()
        for _hid in _stochastic_h_ids:
            _ha = _mol.GetAtom(_hid)
            if _ha is not None and _ha.GetAtomicNum() == 1:
                for _nbr in _ob.OBAtomAtomIter(_ha):
                    if _nbr.GetAtomicNum() > 1:
                        _stochastic_parents.add(int(_nbr.GetIdx()))

        for _pid in _stochastic_parents:
            _atom = _mol.GetAtom(_pid)
            if _atom is None:
                continue
            _h_nbrs = [n for n in _ob.OBAtomAtomIter(_atom) if n.GetAtomicNum() == 1]
            if not _h_nbrs:
                continue
            _heavy_nbrs = [n for n in _ob.OBAtomAtomIter(_atom) if n.GetAtomicNum() > 1]
            _p = np.array([_atom.GetX(), _atom.GetY(), _atom.GetZ()], dtype=np.float64)
            _h_nbrs.sort(key=lambda a: a.GetIdx())
            if len(_heavy_nbrs) == 0:
                _dirs = np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [-1.0 / 3.0, np.sqrt(8.0 / 9.0), 0.0],
                        [-1.0 / 3.0, -np.sqrt(2.0 / 9.0), np.sqrt(2.0 / 3.0)],
                        [-1.0 / 3.0, -np.sqrt(2.0 / 9.0), -np.sqrt(2.0 / 3.0)],
                    ],
                    dtype=np.float64,
                )
                for _k, _ha in enumerate(_h_nbrs):
                    _hv = np.array([_ha.GetX(), _ha.GetY(), _ha.GetZ()], dtype=np.float64)
                    _bl = float(np.linalg.norm(_hv - _p)) or 1.01
                    _new_pos = _p + _bl * _dirs[_k % len(_dirs)]
                    _h_coord_overrides[int(_ha.GetIdx())] = (
                        float(_new_pos[0]),
                        float(_new_pos[1]),
                        float(_new_pos[2]),
                    )
            elif len(_heavy_nbrs) == 1:
                _g = np.array(
                    [_heavy_nbrs[0].GetX(), _heavy_nbrs[0].GetY(), _heavy_nbrs[0].GetZ()],
                    dtype=np.float64,
                )
                _u = _p - _g
                _un = float(np.linalg.norm(_u))
                if _un < 1e-8:
                    continue
                _u = _u / _un
                _ref = np.array([0.0, 0.0, 1.0]) if abs(_u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                _e1 = _ref - float(np.dot(_ref, _u)) * _u
                _e1 = _e1 / float(np.linalg.norm(_e1))
                _e2 = np.cross(_u, _e1)

                _h0 = np.array([_h_nbrs[0].GetX(), _h_nbrs[0].GetY(), _h_nbrs[0].GetZ()], dtype=np.float64) - _p
                _h0_perp = _h0 - float(np.dot(_h0, _u)) * _u
                _h0_norm = float(np.linalg.norm(_h0_perp))
                if _h0_norm < 1e-8:
                    continue
                _c0 = float(np.dot(_h0_perp, _e1)) / _h0_norm
                _s0 = float(np.dot(_h0_perp, _e2)) / _h0_norm
                for _ha in _h_nbrs:
                    _hv = np.array([_ha.GetX(), _ha.GetY(), _ha.GetZ()], dtype=np.float64) - _p
                    _par = float(np.dot(_hv, _u))
                    _perp = _hv - _par * _u
                    _x1 = float(np.dot(_perp, _e1))
                    _x2 = float(np.dot(_perp, _e2))
                    _rx1 = _c0 * _x1 + _s0 * _x2
                    _rx2 = -_s0 * _x1 + _c0 * _x2
                    _new_pos = _p + _par * _u + _rx1 * _e1 + _rx2 * _e2
                    _h_coord_overrides[int(_ha.GetIdx())] = (
                        float(_new_pos[0]),
                        float(_new_pos[1]),
                        float(_new_pos[2]),
                    )

    if _h_coord_overrides:
        _orig_lines = mol2_path.read_text(encoding="utf-8").splitlines(keepends=True)
        _patched_lines = []
        _in_atom_block = False
        for _line in _orig_lines:
            _stripped = _line.strip()
            if _stripped.startswith("@<TRIPOS>"):
                _in_atom_block = _stripped == "@<TRIPOS>ATOM"
                _patched_lines.append(_line)
                continue
            if _in_atom_block and _stripped:
                _parts = _line.split()
                if len(_parts) >= 6 and _parts[0].isdigit():
                    _aid = int(_parts[0])
                    if _aid in _h_coord_overrides:
                        _nx, _ny, _nz = _h_coord_overrides[_aid]
                        _tail = " ".join(_parts[5:])
                        _eol = "\n" if _line.endswith("\n") else ""
                        _patched_lines.append(
                            f"{_aid:7d} {_parts[1]:<7s} {_nx:10.4f}{_ny:10.4f}{_nz:10.4f} {_tail}{_eol}"
                        )
                        continue
            _patched_lines.append(_line)
        mol2_path.write_text("".join(_patched_lines), encoding="utf-8")

# Step 2: Featurize protein (exact featurize_protein.py process_system)
process_system(
    str(mol2_root / "target"),
    save_directory=str(data_dir),
    parse_ligands=False,
)

raw_npz = data_dir / "raw" / "target.npz"
if not raw_npz.exists():
    raise RuntimeError("GrASP process_system failed to produce raw/target.npz")

raw_arr = np.load(raw_npz, allow_pickle=True)
heavy_coords = np.asarray(raw_arr["coords"], dtype=np.float64)

# Step 3: Build PyG graph (exact GASPData defaults: cutoff=5, k_hops=1, sasa_threshold=1e-4)
dataset = GASPData(
    str(data_dir),
    num_cpus=1,
    cutoff=5,
    surface_subgraph_hops=1,
    sasa_threshold=1e-4,
)
dataset.process()
graph, _name = dataset.get(0)

# Step 4: Load exact GATv2 checkpoint & run inference (exact infer_test_set.py defaults)
args = argparse.Namespace(
    model="gatv2",
    weight_groups=1,
    group_layers=12,
    aggregator="multi",
    all_atom_prediction=False,
    k_hops=1,
    sasa_threshold=1e-4,
)
model = initialize_model(args)
state_dict = torch.load(cfg["model_path"], map_location="cpu", weights_only=False)
model.load_state_dict(state_dict)
model.eval()

with torch.no_grad():
    out, _ = model.forward(graph)
    surf_mask = graph.surf_mask
    out_surf = out[surf_mask]
    probs_surf = F.softmax(out_surf, dim=-1).cpu().numpy().astype(np.float64)
    surf_atom_indices = graph.atom_index[surf_mask].cpu().numpy().astype(np.int64)

np.savez(
    "grasp_out.npz",
    heavy_coords=heavy_coords,
    surf_atom_indices=surf_atom_indices,
    surf_probs_pos=probs_surf[:, 1],
)
"""

_VNEGNN_WORKER_SCRIPT = r"""
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
repo_root = Path(cfg["repo_root"])
sys.path.insert(0, str(repo_root))

# Upstream vnegnn moved src/models/utils.py -> src/models/vnegnn/utils.py
spec = importlib.util.spec_from_file_location(
    "src.models.utils", str(repo_root / "src" / "models" / "vnegnn" / "utils.py")
)
utils_mod = importlib.util.module_from_spec(spec)
sys.modules["src.models.utils"] = utils_mod
spec.loader.exec_module(utils_mod)

import esm
import numpy as np
import torch

torch.set_num_threads(1)

from src.models.vnegnn.vnegnn import VNEGNN
from src.utils.graph import neighbour_nodes, sample_fibonacci_grid

# Step 1: Per-chain ESM2-650M embeddings (matching scripts/generate_esm_embeddings.py)
esm_model, alphabet = esm.pretrained.load_model_and_alphabet("esm2_t33_650M_UR50D")
batch_converter = alphabet.get_batch_converter()
esm_model.eval()

chain_embeddings = []
for chain_id, chain_seq in cfg["chains"]:
    _, _, tokens = batch_converter([(chain_id, chain_seq)])
    chain_len = int((tokens != alphabet.padding_idx).sum(1)[0].item())
    with torch.no_grad():
        results = esm_model(tokens, repr_layers=[33], return_contacts=False)
    rep = results["representations"][33][0, 1 : chain_len - 1].cpu().numpy().astype(np.float32)
    chain_embeddings.append(rep)
    del results, tokens

del esm_model, alphabet, batch_converter

esm_features = np.concatenate(chain_embeddings, axis=0)
coords = np.load("ca_coords.npy").astype(np.float32)
n_nodes = int(coords.shape[0])
assert esm_features.shape[0] == n_nodes, f"ESM len {esm_features.shape[0]} != {n_nodes}"

# Step 2: Load exact checkpoint & hyperparameters
ckpt = torch.load(cfg["ckpt_path"], map_location="cpu", weights_only=False)
hparams = ckpt["hyper_parameters"]
scaling_factor = float(hparams.get("scaling_factor", 5.0))
num_global_nodes = int(hparams.get("number_of_global_nodes", 8))

backbone = VNEGNN(
    input_features=int(hparams["input_features"]),
    node_features=int(hparams["node_features"]),
    edge_features=int(hparams["edge_features"]),
    hidden_features=int(hparams["hidden_features"]),
    out_features=int(hparams["out_features"]),
    num_layers=int(hparams["num_layers"]),
    act=hparams["act"],
    dropout=float(hparams["dropout"]),
    node_aggr=hparams["node_aggr"],
    cord_aggr=hparams["cord_aggr"],
    residual=bool(hparams["residual"]),
    norm_coords=bool(hparams["norm_coords"]),
    norm_coors_scale_init=float(hparams["norm_coors_scale_init"]),
    norm_feats=bool(hparams["norm_feats"]),
    initialization_gain=float(hparams["initialization_gain"]),
    weight_share=bool(hparams["weight_share"]),
)

raw_sd = ckpt["state_dict"]
clean_sd = {
    (k[len("model.") :] if k.startswith("model.") else k): v
    for k, v in raw_sd.items()
}
backbone.load_state_dict(clean_sd, strict=True)
backbone.eval()

# Step 3: Build hetero graph (matching src/datasets/utils.py + src/utils/graph.py + configs/data/default.yaml)
pos_atom_unscaled = torch.from_numpy(coords).float()
src_aa, dst_aa = neighbour_nodes(
    coords,
    neigh_dist_cutoff=float(cfg["neigh_dist_cutoff"]),
    max_neighbour=int(cfg["max_neighbours"]),
)
edge_index_atom_atom = torch.tensor([src_aa, dst_aa], dtype=torch.long)

x_atom = torch.from_numpy(esm_features).float()
x_global_node = x_atom.mean(dim=0, keepdim=True).repeat(num_global_nodes, 1)

centroid = pos_atom_unscaled.mean(dim=0)
radius = torch.norm(pos_atom_unscaled - centroid, dim=1).max().unsqueeze(0)
pos_global_node_unscaled = sample_fibonacci_grid(
    centroid=centroid,
    radius=radius,
    num_points=num_global_nodes,
    random_rotations=False,
).float()

src_atom = torch.arange(n_nodes, dtype=torch.long).repeat(num_global_nodes)
dst_global = torch.arange(num_global_nodes, dtype=torch.long).repeat_interleave(n_nodes)
edge_index_atom_global = torch.stack([src_atom, dst_global], dim=0)
edge_index_global_atom = torch.stack([dst_global, src_atom], dim=0)

# CRITICAL coordinate scaling by hparams['scaling_factor'] = 5.0 (bindingsites.py lines 132, 134)
pos_atom_scaled = pos_atom_unscaled / scaling_factor
pos_global_scaled = pos_global_node_unscaled / scaling_factor

with torch.no_grad():
    seg_logits, pos_vn_out, _x_vn_out, conf_logits = backbone(
        x_atom,
        pos_atom_scaled,
        x_global_node,
        pos_global_scaled,
        edge_index_atom_atom,
        edge_index_atom_global,
        edge_index_global_atom,
    )
    # Emit raw DiceLoss segmentation logits matching official BindingSitesWrapper.forward()
    # (src/wrappers/bindingsites.py:154) instead of float32 torch.sigmoid(), which underflows
    # to exact 0.0 for logits < -88.72 and collapses 88-99.9% of residue rankings.
    seg_scores = seg_logits.squeeze(-1).cpu().numpy().astype(np.float64)
    vn_conf = torch.sigmoid(conf_logits.squeeze(-1)).cpu().numpy().astype(np.float64)

np.savez(
    "vnegnn_out.npz",
    seg_logits=seg_scores,
    seg_probs=seg_scores,
    vn_conf=vn_conf,
)
"""


# ---------------------------------------------------------------------------
# 1. PocketMinerSolver
# ---------------------------------------------------------------------------


class PocketMinerSolver(AllostericSolver):
    """PocketMiner GVP-GNN cryptic pocket opening predictor (Meller et al. 2023)."""

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
    ) -> None:
        self.canonicalize_se3 = bool(canonicalize_se3)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="pocketminer",
            family="gvp_cryptic_pocket",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="MD_Trajectory_Labels",
            leakage_clean_targets=get_leakage_clean_targets("pocketminer"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self.canonicalize_se3,
            raw_native_se3_drift=0.714421,
            hyperparameters={
                "model_class": "MQAModel",
                "node_features": [8, 50],
                "edge_features": [1, 32],
                "hidden_dim": [16, 100],
                "num_layers": 4,
                "dropout": 0.1,
                "k_neighbors": 30,
                "ablate_sidechain_vectors": True,
                "R3_ca_compatible": False,
                "fidelity_note_lf09": "Multi-chain (1, L, 4, 3) concatenation matches upstream validate_performance_on_xtals.py:22-36 and preserves inter-chain k-NN edges.",
                "canonicalize_se3": self.canonicalize_se3,
                "raw_native_se3_drift_1btl": 0.714421,
                "raw_native_se3_drift_3chy": 0.589469,
                "canonicalized_se3_drift_1btl": 0.0,
                "canonicalized_se3_drift_3chy": 0.0,
                "checkpoint_sha256": get_model_checkpoint_sha256("pocketminer"),
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        t0 = time.perf_counter()
        n = len(structure.residues)
        if n == 0:
            raise ValueError("PocketMinerSolver requires a non-empty CleanedStructure.")
        if _is_ca_only_structure(structure):
            raise RuntimeError(
                "PocketMiner requires full backbone [N, CA, C, O] coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only inputs collapse local backbone frames (HF-02)."
            )

        work_struct = (
            canonicalize_se3_structure(structure) if self.canonicalize_se3 else structure
        )
        x_nm, seq_ids, mask, order = build_pocketminer_backbone_tensors(
            work_struct,
            canonical_order=self.canonicalize_se3,
        )

        repo_src = ml_tool_path("repos/pocketminer/src")
        nn_path = ml_tool_path("repos/pocketminer/models/pocketminer")
        py_exe = ml_env_python("ml_tf2")

        with tempfile.TemporaryDirectory(prefix="pocketminer_") as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            np.savez(tmpdir / "inputs.npz", X=x_nm, S=seq_ids, mask=mask)
            (tmpdir / "config.json").write_text(
                json.dumps({"repo_src": str(repo_src), "nn_path": str(nn_path)}),
                encoding="utf-8",
            )
            _run_subprocess_script(
                py_exe,
                _POCKETMINER_WORKER_SCRIPT,
                tmpdir,
                env=ml_cache_env(),
                timeout=self.timeout_sec,
                label="pocketminer",
            )
            preds_ordered = np.load(tmpdir / "preds.npy").astype(np.float64).ravel()

        if preds_ordered.shape[0] != n:
            raise RuntimeError(
                f"PocketMiner output length {preds_ordered.shape[0]} != n_residues {n}."
            )

        scores = np.zeros(n, dtype=np.float64)
        for pos, orig_idx in enumerate(order):
            scores[orig_idx] = float(preds_ordered[pos])

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 2. PeSToSolver
# ---------------------------------------------------------------------------


class PeSToSolver(AllostericSolver):
    """PeSTo Parameter-free Geometric Transformer (Krapp et al. 2023), ch3 (ligand)."""

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
    ) -> None:
        self.canonicalize_se3 = bool(canonicalize_se3)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="pesto",
            family="geometric_transformer_interface",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="BioLiP_PDB_114k",
            leakage_clean_targets=get_leakage_clean_targets("pesto"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self.canonicalize_se3,
            raw_native_se3_drift=0.01552,
            hyperparameters={
                "model_version": "i_v4_1_2021-09-07_11-21",
                "output_channel": PESTO_LIGAND_CHANNEL,
                "output_channel_name": PESTO_CHANNELS[PESTO_LIGAND_CHANNEL],
                "max_num_nn": 64,
                "R3_ca_compatible": False,
                "canonicalize_se3": self.canonicalize_se3,
                "raw_native_se3_drift_1btl": 0.01552,
                "raw_native_se3_drift_3chy": 0.014017,
                "canonicalized_se3_drift_1btl": 0.0,
                "canonicalized_se3_drift_3chy": 0.0,
                "checkpoint_sha256": get_model_checkpoint_sha256("pesto"),
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        t0 = time.perf_counter()
        n = len(structure.residues)
        if n == 0:
            raise ValueError("PeSToSolver requires a non-empty CleanedStructure.")
        if _is_ca_only_structure(structure):
            raise RuntimeError(
                "PeSTo requires all-atom heavy coordinates (R1/R2); Cα-only R3 structures "
                "are rejected by upstream PeSTo filter_non_atomic_subunits."
            )

        work_struct = (
            canonicalize_se3_structure(structure) if self.canonicalize_se3 else structure
        )

        repo_root = ml_tool_path("repos/PeSTo")
        save_dir = repo_root / "model" / "save" / "i_v4_1_2021-09-07_11-21"
        model_path = save_dir / "model.pt"
        py_exe = ml_env_python("ml_torch")

        with tempfile.TemporaryDirectory(prefix="pesto_") as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            pdb_path = tmpdir / "input.pdb"
            if self.canonicalize_se3:
                residue_map = write_cleaned_pdb(work_struct, pdb_path)
            else:
                residue_map = _write_raw_order_pdb(work_struct, pdb_path)
            lookup = build_pdb_residue_lookup(residue_map)

            (tmpdir / "config.json").write_text(
                json.dumps(
                    {
                        "repo_root": str(repo_root),
                        "save_dir": str(save_dir),
                        "model_path": str(model_path),
                        "pdb_path": str(pdb_path),
                    }
                ),
                encoding="utf-8",
            )
            _run_subprocess_script(
                py_exe,
                _PESTO_WORKER_SCRIPT,
                tmpdir,
                env=ml_cache_env(),
                timeout=self.timeout_sec,
                label="pesto",
            )
            probs = np.load(tmpdir / "probs.npy")
            resid_keys = json.loads((tmpdir / "resid_keys.json").read_text(encoding="utf-8"))

        lig_probs = extract_pesto_ligand_scores(probs, len(resid_keys), channel=PESTO_LIGAND_CHANNEL)

        scores = np.zeros(n, dtype=np.float64)
        matched = 0
        for row_idx, (ch_val, rs_val, ic_val) in enumerate(resid_keys):
            orig_idx = lookup.get((str(ch_val), int(rs_val), str(ic_val)))
            if orig_idx is not None:
                scores[orig_idx] = float(lig_probs[row_idx])
                matched += 1

        if matched == 0:
            raise RuntimeError("PeSTo produced zero matched residues against input structure.")

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 3. GrASPSolver
# ---------------------------------------------------------------------------


class GrASPSolver(AllostericSolver):
    """GrASP GATv2 surface-graph binding-site predictor (Smith et al. 2024)."""

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
    ) -> None:
        self.canonicalize_se3 = bool(canonicalize_se3)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="grasp",
            family="gatv2_surface_graph",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_scPDB2017",
            leakage_clean_targets=get_leakage_clean_targets("grasp"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self.canonicalize_se3,
            raw_native_se3_drift=0.864613,
            hyperparameters={
                "model_arch": "gatv2",
                "weight_groups": 1,
                "group_layers": 12,
                "aggregator": "multi",
                "cutoff_angstrom": 5.0,
                "surface_subgraph_hops": 1,
                "sasa_threshold": 1e-4,
                "checkpoint_rel": GRASP_DEFAULT_CHECKPOINT_REL,
                "residue_aggregation": "max_surface_atom_prob",
                "R3_ca_compatible": False,
                "canonicalize_se3": self.canonicalize_se3,
                "raw_native_se3_drift_1btl": 0.864613,
                "raw_native_se3_drift_3chy": 0.840557,
                "canonicalized_se3_drift_1btl": 0.0,
                "canonicalized_se3_drift_3chy": 0.0,
                "checkpoint_sha256": get_model_checkpoint_sha256("grasp"),
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        t0 = time.perf_counter()
        n = len(structure.residues)
        if n == 0:
            raise ValueError("GrASPSolver requires a non-empty CleanedStructure.")
        if _is_ca_only_structure(structure):
            raise RuntimeError(
                "GrASP requires all-atom heavy coordinates (R1/R2); Cα-only R3 structures "
                "are incompatible with OpenBabel/RDKit all-atom surface featurization."
            )

        work_struct = (
            canonicalize_se3_structure(structure) if self.canonicalize_se3 else structure
        )

        repo_root = ml_tool_path("repos/GrASP")
        model_path = repo_root / "trained_models" / GRASP_DEFAULT_CHECKPOINT_REL
        py_exe = ml_env_python("ml_torch")

        with tempfile.TemporaryDirectory(prefix="grasp_") as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            pdb_path = tmpdir / "input.pdb"
            if self.canonicalize_se3:
                write_cleaned_pdb(work_struct, pdb_path)
            else:
                _write_raw_order_pdb(work_struct, pdb_path)

            (tmpdir / "config.json").write_text(
                json.dumps(
                    {
                        "repo_root": str(repo_root),
                        "model_path": str(model_path),
                        "pdb_path": str(pdb_path),
                        "canonicalize_se3": self.canonicalize_se3,
                    }
                ),
                encoding="utf-8",
            )
            _run_subprocess_script(
                py_exe,
                _GRASP_WORKER_SCRIPT,
                tmpdir,
                env=ml_cache_env({"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}),
                timeout=self.timeout_sec,
                label="grasp",
            )
            out = np.load(tmpdir / "grasp_out.npz")
            heavy_coords = out["heavy_coords"]
            surf_atom_indices = out["surf_atom_indices"]
            surf_probs_pos = out["surf_probs_pos"]

        scores = aggregate_grasp_surface_probs_to_residues(
            heavy_coords,
            surf_atom_indices,
            surf_probs_pos,
            work_struct,
        )

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 4. VNEGNNSolver
# ---------------------------------------------------------------------------


class VNEGNNSolver(AllostericSolver):
    """VN-EGNN Virtual-Node Equivariant GNN (Sestak et al. 2024) + ESM2-650M."""

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
    ) -> None:
        self.canonicalize_se3 = bool(canonicalize_se3)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="vn_egnn",
            family="virtual_node_egnn",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_scPDB2017",
            leakage_clean_targets=get_leakage_clean_targets("vnegnn"),
            r3_policy="native_ca",
            uses_se3_canonicalization=self.canonicalize_se3,
            raw_native_se3_drift=1.0,
            hyperparameters={
                "backbone": "VNEGNN",
                "input_features": 1280,
                "num_layers": 5,
                "number_of_global_nodes": VNEGNN_NUM_GLOBAL_NODES,
                "scaling_factor": VNEGNN_SCALING_FACTOR,
                "neigh_dist_cutoff": VNEGNN_NEIGH_DIST_CUTOFF,
                "max_neighbours": VNEGNN_MAX_NEIGHBOURS,
                "sampling_strategy": "fibonacci_deterministic",
                "esm_model": "esm2_t33_650M_UR50D",
                "R3_ca_compatible": True,
                "canonicalize_se3": self.canonicalize_se3,
                "raw_native_se3_drift_1btl": 1.0,
                "raw_native_se3_drift_3chy": 1.0,
                "canonicalized_se3_drift_1btl": 0.0,
                "canonicalized_se3_drift_3chy": 0.0,
                "checkpoint_sha256": get_model_checkpoint_sha256("vnegnn"),
            },
            version="0.2.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        t0 = time.perf_counter()
        n = len(structure.residues)
        if n == 0:
            raise ValueError("VNEGNNSolver requires a non-empty CleanedStructure.")

        work_struct = (
            canonicalize_se3_structure(structure) if self.canonicalize_se3 else structure
        )
        chains, ca_coords, order = group_chains_for_vnegnn(
            work_struct,
            canonical_order=self.canonicalize_se3,
        )

        repo_root = ml_tool_path("repos/vnegnn")
        ckpt_path = ml_tool_path("models/vnegnn/best_model.ckpt")
        py_exe = ml_env_python("ml_torch")

        with tempfile.TemporaryDirectory(prefix="vnegnn_") as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            np.save(tmpdir / "ca_coords.npy", ca_coords)
            (tmpdir / "config.json").write_text(
                json.dumps(
                    {
                        "repo_root": str(repo_root),
                        "ckpt_path": str(ckpt_path),
                        "chains": [[cid, seq] for cid, seq, _ in chains],
                        "neigh_dist_cutoff": VNEGNN_NEIGH_DIST_CUTOFF,
                        "max_neighbours": VNEGNN_MAX_NEIGHBOURS,
                    }
                ),
                encoding="utf-8",
            )
            _run_subprocess_script(
                py_exe,
                _VNEGNN_WORKER_SCRIPT,
                tmpdir,
                env=ml_cache_env({"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}),
                timeout=self.timeout_sec,
                label="vnegnn",
            )
            out = np.load(tmpdir / "vnegnn_out.npz")
            raw_seg = out["seg_logits"] if "seg_logits" in out.files else out["seg_probs"]
            seg_scores = raw_seg.astype(np.float64).ravel()

        if seg_scores.shape[0] != n:
            raise RuntimeError(
                f"VN-EGNN output length {seg_scores.shape[0]} != n_residues {n}."
            )

        scores = np.zeros(n, dtype=np.float64)
        for pos, orig_idx in enumerate(order):
            scores[orig_idx] = float(seg_scores[pos])

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


_UNISITE_3D_WORKER_SCRIPT = r"""
import json
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.utils.cpp_extension as _ce
import torch.utils.file_baton as _fb

if not hasattr(_ce, "FileBaton"):
    _ce.FileBaton = _fb.FileBaton

# Mechanical shim for Apple Clang on macOS arm64: strip unsupported -fopenmp from torchdrug JIT flags
_orig_ce_load = _ce.load


def _compat_ce_load(*args, **kwargs):
    if "extra_cflags" in kwargs and kwargs["extra_cflags"]:
        kwargs["extra_cflags"] = [f for f in kwargs["extra_cflags"] if f != "-fopenmp"]
    elif len(args) >= 3 and args[2]:
        args = list(args)
        args[2] = [f for f in args[2] if f != "-fopenmp"]
        args = tuple(args)
    return _orig_ce_load(*args, **kwargs)


_ce.load = _compat_ce_load

import rdkit.Chem.Draw as _rdraw
if not hasattr(_rdraw, "mplCanvas"):
    _rdraw.mplCanvas = types.ModuleType("mplCanvas")
    _rdraw.mplCanvas.Canvas = object

# Deterministic pure-PyTorch shim for torch_cluster (knn_graph, radius_graph)
_tc = types.ModuleType("torch_cluster")


def _knn_graph(x, k, batch=None, loop=False, flow="source_to_target", cosine=False, num_workers=1):
    n = int(x.shape[0])
    if n <= 1:
        return torch.zeros((2, 0), dtype=torch.long, device=x.device)
    d = torch.cdist(x, x)
    if not loop:
        d.fill_diagonal_(float("inf"))
    k_eff = min(int(k), max(0, n - (0 if loop else 1)))
    _, idx = torch.topk(d, k=k_eff, dim=1, largest=False)
    dst = torch.arange(n, device=x.device).unsqueeze(1).expand_as(idx).reshape(-1)
    src = idx.reshape(-1)
    return torch.stack([src, dst], dim=0) if flow == "source_to_target" else torch.stack([dst, src], dim=0)


def _radius_graph(x, r, batch=None, loop=False, max_num_neighbors=32, flow="source_to_target", num_workers=1):
    n = int(x.shape[0])
    if n <= 1:
        return torch.zeros((2, 0), dtype=torch.long, device=x.device)
    d = torch.cdist(x, x)
    mask = d <= float(r)
    if not loop:
        mask.fill_diagonal_(False)
    dst, src = torch.where(mask)
    return torch.stack([src, dst], dim=0) if flow == "source_to_target" else torch.stack([dst, src], dim=0)


_tc.knn_graph = _knn_graph
_tc.radius_graph = _radius_graph
sys.modules["torch_cluster"] = _tc

cfg = json.loads((Path.cwd() / "config.json").read_text(encoding="utf-8"))
sys.path.insert(0, cfg["repo_root"])

import esm  # noqa: E402
from rdkit import Chem  # noqa: E402
import torchdrug  # noqa: E402
from unisite.data import residue_constants  # noqa: E402
from unisite.model import detector  # noqa: E402

torch.set_num_threads(1)
esm_model, alphabet = esm.pretrained.load_model_and_alphabet(cfg["esm_path"])
esm_model.eval()
batch_converter = alphabet.get_batch_converter()

model_conf = SimpleNamespace(
    node_embed_size=256,
    num_queries=32,
    num_classes=1,
    no_heads=8,
    dropout=0.1,
    aux_loss=True,
    model_type="structure",
    enc_layers=6,
    gearnet_weight="",
    dec_layers=6,
    dim_feedforward=1024,
    embed=SimpleNamespace(index_embed_size=32, aatype_embed_size=64),
)
net = detector.DetectorNetwork(model_conf)
ckpt = torch.load(cfg["ckpt_path"], map_location="cpu", weights_only=False)
state = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
net.load_state_dict(state, strict=True)
net.eval()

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

chain_results = []
for ch_pdb in cfg["chain_pdbs"]:
    mol = Chem.MolFromPDBFile(ch_pdb, removeHs=True, sanitize=False)
    if mol is None:
        raise RuntimeError(f"RDKit failed to parse chain PDB: {ch_pdb}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        protein = torchdrug.data.Protein.from_molecule(mol)
        protein.view = "residue"
    seq = protein.to_sequence().replace(".", "")
    L = len(seq)
    if L == 0 or int(protein.num_residue) != L:
        chain_results.append({"res_nums": [], "probs": []})
        continue
    restypes = residue_constants.restypes
    seq_x = [r if r in restypes else "X" for r in seq]
    aatype = torch.tensor([residue_constants.restype_order_with_x[r] for r in seq_x], dtype=torch.long).unsqueeze(0)
    seq_idx = (torch.arange(L, dtype=torch.long) + 1).unsqueeze(0)
    res_mask = torch.ones((1, L), dtype=torch.bool)
    esm_emb = _embed_seq(seq).unsqueeze(0)
    packed = torchdrug.data.Protein.pack([protein])
    res_nums = [int(x) for x in protein.residue_number.tolist()]
    map_dict = {str(r): str(i + 1) for i, r in enumerate(res_nums)}
    feats = {
        "aatype": aatype,
        "seq_idx": seq_idx,
        "res_mask": res_mask,
        "esm_embed": esm_emb,
        "graph": packed,
        "map_dict": [map_dict],
        "length": [L],
    }
    with torch.no_grad():
        out = net(feats)
        cls_p = out["pred_logits"][0].softmax(-1)[:, 0]  # [Q]
        mask_p = out["pred_masks"][0][:, :L].sigmoid()   # [Q, L]
        res_p = (cls_p[:, None] * mask_p).max(dim=0).values.cpu().numpy()
    chain_results.append({"res_nums": res_nums, "probs": [float(v) for v in res_p]})

(Path.cwd() / "unisite_3d_out.json").write_text(json.dumps({"chains": chain_results}), encoding="utf-8")
"""


class UniSite3DSolver(AllostericSolver):
    """Pure Deep Learning: UniSite-3D end-to-end set-prediction detector (Fan et al., NeurIPS 2025 Spotlight)."""

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self.canonicalize_se3 = bool(canonicalize_se3)
        self.timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="unisite_3d",
            family="set_prediction_gnn",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="UniSite_DS_UniProt_CrossStructure",
            leakage_clean_targets=get_leakage_clean_targets("unisite_3d"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self.canonicalize_se3,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "architecture": "GearNetTransformer_DETR_32.8M",
                "checkpoint": "uniste_3d_all.pth",
                "esm_model": "esm2_t33_650M_UR50D",
                "num_queries": 32,
                "residue_aggregation": "max_query_cls_prob_times_mask_prob",
                "canonicalize_se3": self.canonicalize_se3,
                "checkpoint_sha256": get_model_checkpoint_sha256("unisite_3d"),
                "R3_ca_compatible": False,
            },
            version="0.1.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        _ = (graph, orthosteric_keys, seed)
        t0 = time.perf_counter()
        n = len(structure.residues)
        if n == 0:
            raise ValueError("UniSite3DSolver requires a non-empty CleanedStructure.")
        if _is_ca_only_structure(structure):
            raise RuntimeError(
                "UniSite3DSolver requires all-atom heavy coordinates for RDKit/TorchDrug "
                "protein graph construction (Tier R1/R2); Tier R3 C-alpha-only structures are unsupported."
            )

        work_struct = (
            canonicalize_se3_structure(structure) if self.canonicalize_se3 else structure
        )
        repo_root = ml_tool_path("repos/unisite")
        ckpt_path = ml_tool_path("models/unisite/uniste_3d_all.pth")
        esm_path = ml_tool_path("models/torch_cache/hub/checkpoints/esm2_t33_650M_UR50D.pt")
        py_exe = ml_env_python("ml_torch")

        # Group residues by chain in canonical order and write one PDB per chain
        by_chain: dict[str, list[int]] = {}
        order = canonical_residue_order(work_struct) if self.canonicalize_se3 else list(range(n))
        for orig_idx in order:
            by_chain.setdefault(work_struct.residues[orig_idx].chain, []).append(orig_idx)

        with tempfile.TemporaryDirectory(prefix="unisite3d_") as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            chain_pdbs: list[str] = []
            chain_resmaps: list[dict[int, int]] = []
            for ch_idx, ch_id in enumerate(sorted(by_chain)):
                idxs = by_chain[ch_id]
                # Write a minimal single-chain PDB with sequential 1..L resseq for exact 1-to-1 mapping
                pdb_path = tmpdir / f"chain_{ch_idx}.pdb"
                lines: list[str] = []
                resseq_to_orig: dict[int, int] = {}
                atom_serial = 1
                for seq_pos, orig_idx in enumerate(idxs, start=1):
                    res = work_struct.residues[orig_idx]
                    resseq_to_orig[seq_pos] = orig_idx
                    resname = res.comp.strip().upper()[:3].rjust(3)
                    for aname, elem, xyz in work_struct.heavy_atoms_by_idx[orig_idx]:
                        a_str = f" {aname:<3s}" if len(aname) < 4 else f"{aname[:4]:<4s}"
                        el_str = (elem.strip().upper() or aname.strip()[0])[:2].rjust(2)
                        lines.append(
                            f"ATOM  {atom_serial:5d} {a_str} {resname} A{seq_pos:4d}    "
                            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el_str}\n"
                        )
                        atom_serial += 1
                lines.append("END\n")
                pdb_path.write_text("".join(lines), encoding="utf-8")
                chain_pdbs.append(str(pdb_path))
                chain_resmaps.append(resseq_to_orig)

            (tmpdir / "config.json").write_text(
                json.dumps(
                    {
                        "repo_root": str(repo_root),
                        "ckpt_path": str(ckpt_path),
                        "esm_path": str(esm_path),
                        "chain_pdbs": chain_pdbs,
                    }
                ),
                encoding="utf-8",
            )
            import os as _os

            _unisite_env = ml_cache_env(
                {
                    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                    "PATH": f"{py_exe.parent}:{_os.environ.get('PATH', '')}",
                }
            )
            _run_subprocess_script(
                py_exe,
                _UNISITE_3D_WORKER_SCRIPT,
                tmpdir,
                env=_unisite_env,
                timeout=self.timeout_sec,
                label="unisite_3d",
            )
            out_data = json.loads((tmpdir / "unisite_3d_out.json").read_text(encoding="utf-8"))

        scores = np.zeros(n, dtype=np.float64)
        for ch_out, resseq_to_orig in zip(out_data["chains"], chain_resmaps):
            for rnum, prob in zip(ch_out["res_nums"], ch_out["probs"]):
                orig_idx = resseq_to_orig.get(int(rnum))
                if orig_idx is not None and math.isfinite(float(prob)):
                    scores[orig_idx] = float(prob)

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


__all__ = [
    "GRASP_DEFAULT_CHECKPOINT_REL",
    "PESTO_CHANNELS",
    "PESTO_LIGAND_CHANNEL",
    "POCKETMINER_AA_LOOKUP",
    "VNEGNN_MAX_NEIGHBOURS",
    "VNEGNN_NEIGH_DIST_CUTOFF",
    "VNEGNN_NUM_GLOBAL_NODES",
    "VNEGNN_SCALING_FACTOR",
    "GrASPSolver",
    "PeSToSolver",
    "PocketMinerSolver",
    "UniSite3DSolver",
    "VNEGNNSolver",
    "aggregate_grasp_surface_probs_to_residues",
    "build_pocketminer_backbone_tensors",
    "canonical_residue_order",
    "extract_pesto_ligand_scores",
    "group_chains_for_vnegnn",
]
