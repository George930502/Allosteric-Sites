"""M3/M4 Protein Language Model (pLM) and Foundation Model allosteric solvers.

Implements four exact-checkpoint ML/DL baselines under the unified ``AllostericSolver``
contract (``paradigm="ml_dl"``, ``track="B"``, ``uses_external_ml=True``,
``uses_custom_graph=True``, ``uses_orthosteric_seed=False``):

1. :class:`BindEmbed21Solver` (``solver_name="bindembed21"``, M3):
   Zero-MSA ``bindEmbed21DL`` 5-CNN ensemble over ``ProtT5-XL-UniRef50`` embeddings,
   extracting channel 2 (``small_molecule``) per-residue binding probabilities across
   all chains. Intrinsically SE(3)-invariant and R3 Cα-compatible.
2. :class:`DeepAlloSolver` (``solver_name="deepallo"``, M3):
   Fine-tuned ``ProtBert-BFD`` multi-task encoder (``deepallo-mtl``) combined with
   19 ``fpocket`` geometric descriptors scored by the exact AutoGluon 1.1.1
   ``WeightedEnsemble_L3`` predictor (``deepallo-automl``), projected onto pocket-lining
   residues by maximum pocket probability. SE(3)-canonicalized before ``fpocket``;
   requires all-atom geometry (raises ``RuntimeError`` on R3 Cα-only structures).
3. :class:`CryptoBenchSolver` (``solver_name="cryptobench"``, M4):
   ``ESM2-3B`` (``facebook/esm2_t36_3B_UR50D``, ``bfloat16``) embeddings scored by the
   official OSF ``pz4a9/best_trained`` TF2 SavedModel (``compile=False``), extracting
   channel 1 (cryptic binding probability) across all chains with deterministic
   overlapping sliding-window inference for chains longer than 1022 residues.
   Intrinsically SE(3)-invariant and R3 Cα-compatible.
4. :class:`IFSiteSolver` (``solver_name="ifsite"``, M4):
   ``ESM-IF1`` (``esm_if1_gvp4_t16_142M_UR50``) 512-dim structural encoder paired with
   the official 40-model LightGBM ensemble (``lgbm_if1_0..39.pkl``), reporting mean
   ensemble binding probability across all chains. Uses exact ``[N, CA, C]`` backbone
   coordinates when present and deterministic SE(3)-equivariant virtual ``N/C``
   reconstruction from the Cα trace on R3 Cα-only structures.

Every external Python environment and binary runs inside a fresh
``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir`` so zero scratch files leak.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from allostery.ml._shared import (
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    resolve_tool,
    write_cleaned_pdb,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle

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
    # Modified / ambiguous residues mapped per official ProtT5 / DeepAllo / ESM conventions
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


def compute_sliding_windows(
    seq_len: int,
    *,
    max_window: int = 1022,
    stride: int = 512,
) -> list[tuple[int, int]]:
    """Compute deterministic ``(start, end)`` windows covering ``[0, seq_len)``.

    For ``seq_len <= max_window``, returns ``[(0, seq_len)]`` (single exact forward pass).
    For longer chains, steps by ``stride`` and appends a final tail window
    ``(seq_len - max_window, seq_len)`` if needed so every residue is covered.
    """
    if seq_len <= 0:
        return []
    if seq_len <= max_window:
        return [(0, seq_len)]
    step = max(1, min(int(stride), int(max_window)))
    windows: list[tuple[int, int]] = []
    start = 0
    while start + max_window < seq_len:
        windows.append((start, start + max_window))
        start += step
    tail = (seq_len - max_window, seq_len)
    if not windows or windows[-1] != tail:
        windows.append(tail)
    return windows


def parse_fpocket_19_features(info_txt: str) -> list[list[float]]:
    """Parse exact 19-feature vectors per pocket from an ``fpocket`` ``*_info.txt`` file.

    Matches ``.tools/repos/DeepAllo/utils/pocket_feature.py``: each pocket block spans
    21 lines (1 header line + 19 ``Key :\\tvalue`` descriptor lines + 1 blank line).
    Handles both strict 21-line blocks and minor trailing whitespace variations.
    """
    blocks: list[list[float]] = []
    current: list[float] | None = None
    for raw_line in info_txt.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("Pocket ") and stripped.endswith(":"):
            if current is not None and len(current) == 19:
                blocks.append(current)
            current = []
            continue
        if current is None or not stripped:
            continue
        if ":" in raw_line:
            val_str = raw_line.split(":", 1)[1].strip()
            try:
                current.append(float(val_str))
            except ValueError:
                continue
    if current is not None and len(current) == 19:
        blocks.append(current)
    return blocks


def parse_fpocket_pocket_residues(
    pocket_pdb_text: str,
    residue_lookup: dict[tuple[str, int, str], int],
) -> list[int]:
    """Extract sorted unique original residue indices from an ``fpocket`` ``pocketK_atm.pdb``."""
    matched: set[int] = set()
    for line in pocket_pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if len(line) < 27:
            continue
        pdb_chain = line[21:22].strip() or "A"
        resseq_str = line[22:26].strip()
        icode = line[26:27].strip()
        try:
            resseq = int(resseq_str)
        except ValueError:
            continue
        idx = residue_lookup.get((pdb_chain, resseq, icode))
        if idx is None and icode:
            idx = residue_lookup.get((pdb_chain, resseq, ""))
        if idx is not None:
            matched.add(idx)
    return sorted(matched)


def deterministic_fpocket_volume(
    pqr_text: str,
    *,
    shrink: float = 1.60,
    n_samples: int = 50_000,
    seed: int = 42,
) -> float:
    """Compute a deterministic alpha-sphere pocket volume from ``pocketK_vert.pqr``.

    ``fpocket`` 4.x estimates ``Volume`` (feature #7 in ``*_info.txt``) via 300-sample
    Monte Carlo seeded by ``srand(time(NULL))``, causing ``~5-10 A^3`` wall-clock jitter
    that can flip downstream AutoGluon tree splits. Using a fixed-seed 50,000-sample
    Monte Carlo estimate over canonically sorted alpha spheres (radius ``r - 1.60 A``)
    reproduces ``fpocket``'s volume to within ~1% while guaranteeing exact ``0.0`` drift.
    """
    centers: list[tuple[float, float, float]] = []
    radii: list[float] = []
    for line in pqr_text.splitlines():
        if not line.startswith("ATOM") or len(line) < 55:
            continue
        parts = line.split()
        if not parts:
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            r = max(0.0, float(parts[-1]) - shrink)
        except ValueError:
            continue
        centers.append((x, y, z))
        radii.append(r)
    if not centers:
        return 0.0
    c_arr = np.asarray(centers, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    order = np.lexsort((r_arr, c_arr[:, 2], c_arr[:, 1], c_arr[:, 0]))
    c_arr = c_arr[order]
    r_arr = r_arr[order]
    lo = np.min(c_arr - r_arr[:, None], axis=0)
    hi = np.max(c_arr + r_arr[:, None], axis=0)
    box_vol = float(np.prod(hi - lo))
    if not math.isfinite(box_vol) or box_vol <= 0.0:
        return 0.0
    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, size=(n_samples, 3))
    inside = np.zeros(n_samples, dtype=bool)
    r2 = r_arr * r_arr
    for i in range(len(r_arr)):
        inside |= np.sum((pts - c_arr[i]) ** 2, axis=1) <= r2[i]
    return round(box_vol * float(np.mean(inside)), 3)


def project_pocket_scores_to_residues(
    n_residues: int,
    pocket_probs: Sequence[float],
    pocket_residue_indices: Sequence[Sequence[int]],
) -> np.ndarray:
    """Project pocket-level probabilities to per-residue scores via max over covering pockets."""
    scores = np.zeros(n_residues, dtype=np.float64)
    for prob, res_indices in zip(pocket_probs, pocket_residue_indices):
        val = float(prob)
        if not math.isfinite(val):
            continue
        for idx in res_indices:
            if 0 <= idx < n_residues and val > scores[idx]:
                scores[idx] = val
    return scores


def _normalize_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        return v / norm
    return fallback.copy()


def build_backbone_coords_per_chain(
    structure: CleanedStructure,
) -> list[dict[str, Any]]:
    """Build exact ``(L, 3, 3)`` ``[N, CA, C]`` backbone arrays per chain for ESM-IF1.

    When all three backbone atoms ``N``, ``CA``, ``C`` are present in
    ``structure.heavy_atoms_by_idx`` (standard R1/R2 structures), uses the exact
    experimental coordinates identically to ``esm.inverse_folding.util``.
    When ``N`` or ``C`` is missing (e.g. R3 Cα-only structures), reconstructs virtual
    ``N`` and ``C`` positions deterministically and SE(3)-equivariantly from the local
    Cα trace (``d(N, CA) = 1.458 A``, ``d(CA, C) = 1.525 A``) so ESM-IF1's GVP encoder
    does not mask out the entire chain.
    """
    by_chain: dict[str, list[tuple[int, str, str, int]]] = {}
    for idx, res in enumerate(structure.residues):
        by_chain.setdefault(res.chain, []).append((res.auth_seq_id, res.ins_code, res.key, idx))

    chains_out: list[dict[str, Any]] = []
    for chain_id in sorted(by_chain):
        ordered = sorted(by_chain[chain_id], key=lambda item: (item[0], item[1], item[2]))
        orig_indices = [idx for _, _, _, idx in ordered]
        length = len(orig_indices)
        coords = np.full((length, 3, 3), np.nan, dtype=np.float64)

        for pos, orig_idx in enumerate(orig_indices):
            atom_map: dict[str, np.ndarray] = {}
            for atom_name, _elem, xyz in structure.heavy_atoms_by_idx[orig_idx]:
                aname = atom_name.strip().upper()
                if aname in ("N", "CA", "C") and aname not in atom_map:
                    atom_map[aname] = np.asarray(xyz, dtype=np.float64)
            ca_xyz = atom_map.get("CA", np.asarray(structure.ca_coords[orig_idx], dtype=np.float64))
            coords[pos, 1, :] = ca_xyz
            if "N" in atom_map:
                coords[pos, 0, :] = atom_map["N"]
            if "C" in atom_map:
                coords[pos, 2, :] = atom_map["C"]

        # Reconstruct any missing N or C deterministically & SE(3)-equivariantly from Cα trace
        ca_trace = coords[:, 1, :]
        used_virtual_nc = False
        for pos in range(length):
            need_n = not bool(np.all(np.isfinite(coords[pos, 0, :])))
            need_c = not bool(np.all(np.isfinite(coords[pos, 2, :])))
            if not (need_n or need_c):
                continue
            used_virtual_nc = True
            ca_i = ca_trace[pos]
            if length == 1:
                t_prev = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                t_next = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                n_perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            else:
                if pos > 0:
                    v_prev = ca_i - ca_trace[pos - 1]
                else:
                    v_prev = ca_trace[1] - ca_i
                if pos + 1 < length:
                    v_next = ca_trace[pos + 1] - ca_i
                else:
                    v_next = ca_i - ca_trace[pos - 1]
                t_prev = _normalize_vec(v_prev, np.array([1.0, 0.0, 0.0], dtype=np.float64))
                t_next = _normalize_vec(v_next, t_prev)
                # Local curvature normal (strictly SE(3)-equivariant, including chain termini)
                bisec = t_next - t_prev
                if float(np.linalg.norm(bisec)) <= 1e-6 and length >= 3:
                    if pos == 0:
                        t_a = _normalize_vec(ca_trace[1] - ca_trace[0], t_prev)
                        t_b = _normalize_vec(ca_trace[2] - ca_trace[1], t_prev)
                        bisec = t_b - t_a
                    elif pos == length - 1:
                        t_a = _normalize_vec(ca_trace[-2] - ca_trace[-3], t_prev)
                        t_b = _normalize_vec(ca_trace[-1] - ca_trace[-2], t_prev)
                        bisec = t_b - t_a
                if float(np.linalg.norm(bisec)) > 1e-6:
                    n_perp = bisec / float(np.linalg.norm(bisec))
                else:
                    cross_ref = np.cross(t_prev, np.array([0.0, 0.0, 1.0], dtype=np.float64))
                    if float(np.linalg.norm(cross_ref)) < 1e-6:
                        cross_ref = np.cross(t_prev, np.array([0.0, 1.0, 0.0], dtype=np.float64))
                    n_perp = _normalize_vec(cross_ref, np.array([0.0, 1.0, 0.0], dtype=np.float64))

            if need_n:
                dir_n = _normalize_vec(-0.92 * t_prev + 0.39 * n_perp, -t_prev)
                coords[pos, 0, :] = ca_i + 1.458 * dir_n
            if need_c:
                dir_c = _normalize_vec(0.92 * t_next + 0.39 * n_perp, t_next)
                coords[pos, 2, :] = ca_i + 1.525 * dir_c

        chains_out.append(
            {
                "chain": chain_id,
                "orig_indices": orig_indices,
                "coords": coords.astype(np.float32).tolist(),
                "used_virtual_nc": used_virtual_nc,
            }
        )
    return chains_out


def _run_python_worker(
    python_exe: Path,
    script_source: str,
    payload: dict[str, Any],
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float = 600.0,
    prefix: str = "plm_worker_",
) -> dict[str, Any]:
    """Run an isolated worker script in ``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir``."""
    if not python_exe.exists():
        raise FileNotFoundError(
            f"Isolated ML Python environment not found at {python_exe}. "
            "Provision .tools/envs/ before running real ML inference."
        )
    env = ml_cache_env(extra_env)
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
            timeout=timeout,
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


# ---------------------------------------------------------------------------
# Subprocess worker scripts (executed in isolated .tools/envs/* interpreters)
# ---------------------------------------------------------------------------

_BINDEMBED21_WORKER_SCRIPT = r'''
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import T5EncoderModel, T5Tokenizer

torch.set_num_threads(1)

in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads(in_path.read_text(encoding="utf-8"))

repo_dir = Path(cfg["repo_dir"])
sys.path.insert(0, str(repo_dir))

model_id = cfg["plm_model_id"]
tokenizer = T5Tokenizer.from_pretrained(model_id, do_lower_case=False, local_files_only=True)
encoder = T5EncoderModel.from_pretrained(model_id, local_files_only=True).float()
encoder.eval()

chain_embeddings = []
with torch.no_grad():
    for ch in cfg["chains"]:
        seq = ch["sequence"]
        length = len(seq)
        if length == 0:
            chain_embeddings.append(np.zeros((0, 1024), dtype=np.float32))
            continue
        spaced = " ".join(list(seq))
        enc = tokenizer([spaced], add_special_tokens=True, padding=False, return_tensors="pt")
        hidden = encoder(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        ).last_hidden_state
        # ProtT5 tokenizer appends </s> at index L (no leading <cls>)
        emb = hidden[0, :length, :].detach().cpu().numpy().astype(np.float32)
        chain_embeddings.append(emb)

del encoder, tokenizer
gc.collect()

checkpoints = []
for idx in range(1, 6):
    ckpt_path = repo_dir / "trained_models" / f"checkpoint{idx}.pt"
    m = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    m.eval()
    checkpoints.append(m)

sigm = torch.nn.Sigmoid()
chain_probs = []
with torch.no_grad():
    for emb in chain_embeddings:
        length = emb.shape[0]
        if length == 0:
            chain_probs.append([])
            continue
        # Shape: [1, 1024, L] matching bindPredict/ml_predictor.py
        x = torch.from_numpy(emb.T).unsqueeze(0).float()
        acc = np.zeros((3, length), dtype=np.float64)
        for m in checkpoints:
            # Call m.conv1(x)[0] instead of squeeze() so L=1 stays (3, 1)
            logits = m.conv1(x)[0]
            probs = sigm(logits).detach().cpu().numpy()
            acc += probs
        mean_probs = acc / float(len(checkpoints))
        # Channel 2 = small_molecule (verified in bindPredict/config.py lines 223-225)
        chain_probs.append([float(v) for v in mean_probs[2, :]])

out_path.write_text(json.dumps({"chain_probs": chain_probs}), encoding="utf-8")
'''

_DEEPALLO_WORKER_SCRIPT = r'''
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from autogluon.tabular import TabularDataset, TabularPredictor
from transformers import AutoModel, BertTokenizer

torch.set_num_threads(1)


class MultiTaskModel(nn.Module):
    """Exact MultiTaskModel architecture from .tools/repos/DeepAllo/inference.py."""

    def __init__(self, model_name: str, num_labels_task1: int, num_labels_task2: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.head1 = nn.Linear(self.encoder.config.hidden_size, num_labels_task1)
        self.head2 = nn.Linear(self.encoder.config.hidden_size, num_labels_task2)

    def forward(self, input1=None, input2=None):
        output1, output2 = None, None
        encoder_output1, encoder_output2 = None, None
        if input1 is not None:
            encoder_output1 = self.encoder(**input1).last_hidden_state
            output1 = self.head1(encoder_output1)
        if input2 is not None:
            encoder_output2 = self.encoder(**input2).last_hidden_state
            output2 = self.head2(encoder_output2)
        return (output1, output2), (encoder_output1, encoder_output2)


in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads(in_path.read_text(encoding="utf-8"))

n_residues = int(cfg["n_residues"])
pockets = cfg["pockets"]
if not pockets:
    out_path.write_text(json.dumps({"pocket_probs": []}), encoding="utf-8")
    sys.exit(0)

plm_id = cfg["plm_model_id"]
tokenizer = BertTokenizer.from_pretrained(plm_id, do_lower_case=False, local_files_only=True)
model = MultiTaskModel(plm_id, 2, 3)
state_dict = torch.load(cfg["mtl_weights_path"], map_location="cpu", weights_only=False)
model.load_state_dict(state_dict)
model.eval()

res_embeddings = np.zeros((n_residues, 1024), dtype=np.float32)
with torch.no_grad():
    for ch in cfg["chains"]:
        seq = ch["sequence"]
        orig_indices = ch["orig_indices"]
        length = len(seq)
        if length == 0:
            continue
        spaced = " ".join(list(seq))
        enc = tokenizer.batch_encode_plus([spaced], add_special_tokens=True, padding=False)
        input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(enc["attention_mask"], dtype=torch.long)
        _, (last_hidden, _) = model(input1={"input_ids": input_ids, "attention_mask": attention_mask})
        token_emb = last_hidden[0, 1 : length + 1, :].detach().cpu().numpy().astype(np.float32)
        for pos, orig_idx in enumerate(orig_indices):
            res_embeddings[int(orig_idx)] = token_emb[pos]

del model, tokenizer, state_dict
gc.collect()

rows = []
valid_pocket_indices = []
for p_idx, p in enumerate(pockets):
    r_idxs = [int(i) for i in p["residue_indices"] if 0 <= int(i) < n_residues]
    if not r_idxs:
        continue
    mean_emb = res_embeddings[r_idxs].astype(np.float64).mean(axis=0)
    poc_feat = np.asarray(p["features_19"], dtype=np.float64)
    rows.append(np.concatenate([mean_emb, poc_feat]))
    valid_pocket_indices.append(p_idx)

pocket_probs = [0.0] * len(pockets)
if rows:
    X_test = np.asarray(rows, dtype=np.float64)
    test_data = TabularDataset(X_test)
    test_data.columns = [str(i) for i in range(1, X_test.shape[1] + 1)]
    predictor = TabularPredictor.load(cfg["automl_dir"])
    preds = predictor.predict_proba(test_data).to_numpy()[:, 1]
    for p_idx, prob in zip(valid_pocket_indices, preds):
        pocket_probs[p_idx] = float(prob)

out_path.write_text(json.dumps({"pocket_probs": pocket_probs}), encoding="utf-8")
'''

_CRYPTOBENCH_WORKER_SCRIPT = r'''
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(1)

in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads(in_path.read_text(encoding="utf-8"))

plm_id = cfg["plm_model_id"]
tokenizer = AutoTokenizer.from_pretrained(plm_id, local_files_only=True)
esm_model = AutoModel.from_pretrained(
    plm_id,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)
esm_model.eval()

all_embeddings = []
chain_lengths = []
with torch.no_grad():
    for ch in cfg["chains"]:
        seq = ch["sequence"]
        windows = ch["windows"]
        length = len(seq)
        chain_lengths.append(length)
        if length == 0:
            continue
        if len(windows) == 1 and windows[0] == [0, length]:
            enc = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
            hidden = esm_model(**enc).last_hidden_state
            emb = hidden[0, 1 : length + 1, :].float().detach().cpu().numpy()
        else:
            acc = np.zeros((length, 2560), dtype=np.float64)
            counts = np.zeros((length, 1), dtype=np.float64)
            for start, end in windows:
                subseq = seq[start:end]
                enc = tokenizer(subseq, return_tensors="pt", add_special_tokens=True)
                hidden = esm_model(**enc).last_hidden_state
                sub_emb = hidden[0, 1 : (end - start) + 1, :].float().detach().cpu().numpy()
                acc[start:end] += sub_emb
                counts[start:end] += 1.0
            emb = (acc / np.maximum(counts, 1.0)).astype(np.float32)
        all_embeddings.append(emb)

# 24 GB RAM guard: free ESM2-3B completely before importing/running TensorFlow SavedModel
del esm_model, tokenizer
gc.collect()

if not all_embeddings:
    out_path.write_text(json.dumps({"chain_probs": [[] for _ in chain_lengths]}), encoding="utf-8")
    sys.exit(0)

X_all = np.concatenate(all_embeddings, axis=0).astype(np.float32)
del all_embeddings
gc.collect()

import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

keras_model = tf.keras.models.load_model(cfg["saved_model_dir"], compile=False)
preds = keras_model.predict(X_all, verbose=0)
# Channel 1 = cryptic binding probability (verified in CryptoBench/src/I-final/Protein.py line 9)
probs_all = np.asarray(preds[:, 1], dtype=np.float64)

chain_probs = []
cursor = 0
for length in chain_lengths:
    seg = probs_all[cursor : cursor + length]
    chain_probs.append([float(v) for v in seg])
    cursor += length

out_path.write_text(json.dumps({"chain_probs": chain_probs}), encoding="utf-8")
'''

_IFSITE_WORKER_SCRIPT = r'''
import gc
import json
import pickle
import sys
from pathlib import Path

import esm
import numpy as np
import torch

torch.set_num_threads(1)

in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads(in_path.read_text(encoding="utf-8"))

model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
model.eval()

chain_embeddings = []
with torch.no_grad():
    for ch in cfg["chains"]:
        coords = np.asarray(ch["coords"], dtype=np.float32)
        if coords.shape[0] == 0:
            chain_embeddings.append(np.zeros((0, 512), dtype=np.float32))
            continue
        if1 = esm.inverse_folding.util.get_encoder_output(model, alphabet, coords)
        chain_embeddings.append(if1.detach().cpu().numpy().astype(np.float32))

del model, alphabet
gc.collect()

models_dir = Path(cfg["models_dir"])
lgbm_models = []
for i in range(40):
    with open(models_dir / f"lgbm_if1_{i}.pkl", "rb") as fh:
        lgbm_models.append(pickle.load(fh))

chain_probs = []
for emb in chain_embeddings:
    if emb.shape[0] == 0:
        chain_probs.append([])
        continue
    acc = np.zeros(emb.shape[0], dtype=np.float64)
    for booster in lgbm_models:
        acc += np.asarray(booster.predict(emb), dtype=np.float64)
    mean_prob = acc / float(len(lgbm_models))
    chain_probs.append([float(v) for v in mean_prob])

out_path.write_text(json.dumps({"chain_probs": chain_probs}), encoding="utf-8")
'''


# ---------------------------------------------------------------------------
# Solver implementations
# ---------------------------------------------------------------------------


class BindEmbed21Solver:
    """Zero-MSA ``bindEmbed21DL`` 5-CNN ensemble over ``ProtT5-XL`` embeddings (M3).

    Extracts channel 2 (``small_molecule``) per-residue binding probabilities averaged
    across ``checkpoint1.pt``..``checkpoint5.pt`` from ``.tools/repos/bindPredict``.
    Operates purely from canonical per-chain residue sequences, making it intrinsically
    SE(3)-invariant (drift ``0.0``) and fully R3 Cα-compatible.
    """

    def __init__(
        self,
        *,
        canonicalize: bool = True,
        timeout: float = 600.0,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._canonicalize = bool(canonicalize)
        self._timeout = float(timeout)
        self.metadata = SolverMetadata(
            solver_name="bindembed21",
            family="plm_foundation",
            paradigm="ml_dl",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="PLM_Pretrained",
            leakage_clean_targets=get_leakage_clean_targets("bindembed21"),
            hyperparameters={
                "R3_ca_compatible": True,
                "mode": "bindEmbed21DL_zero_msa",
                "plm_model_id": "Rostlab/prot_t5_xl_half_uniref50-enc",
                "n_ensemble": 5,
                "output_channel": 2,
                "output_channel_name": "small_molecule",
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": float(raw_native_se3_drift),
                "checkpoint_sha256": get_model_checkpoint_sha256("bindembed21"),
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        residue_keys = [r.key for r in structure.residues]
        if n == 0:
            raise ValueError("Cannot run BindEmbed21Solver on an empty structure.")

        chains = extract_canonical_chain_sequences(structure, replace_rare_with_x=True)
        payload = {
            "repo_dir": str(ml_tool_path("repos/bindPredict")),
            "plm_model_id": "Rostlab/prot_t5_xl_half_uniref50-enc",
            "chains": [{"sequence": ch["sequence"]} for ch in chains],
        }
        result = _run_python_worker(
            ml_env_python("ml_torch"),
            _BINDEMBED21_WORKER_SCRIPT,
            payload,
            timeout=self._timeout,
            prefix="bindembed21_",
        )

        scores = np.zeros(n, dtype=np.float64)
        for ch, probs in zip(chains, result["chain_probs"]):
            if len(probs) != len(ch["orig_indices"]):
                raise RuntimeError(
                    f"BindEmbed21 length mismatch on chain {ch['chain']}: "
                    f"expected {len(ch['orig_indices'])}, got {len(probs)}"
                )
            for orig_idx, val in zip(ch["orig_indices"], probs):
                scores[int(orig_idx)] = float(val) if math.isfinite(float(val)) else 0.0

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=residue_keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


class DeepAlloSolver:
    """``DeepAllo`` fine-tuned ``ProtBert-BFD`` + ``fpocket`` + AutoGluon 1.1.1 solver (M3).

    Runs ``fpocket`` on the canonicalized (or raw, when ``canonicalize=False``) cleaned
    multi-chain PDB, extracts the 19 official ``fpocket`` descriptors per pocket plus
    1024-dim mean pocket residue embeddings from ``deepallo-mtl``, scores each pocket
    with the exact AutoGluon 1.1.1 ``WeightedEnsemble_L3`` predictor, and projects
    pocket probabilities to pocket-lining residues by maximum covering pocket score.
    Incompatible with R3 Cα-only structures (raises ``RuntimeError`` per fixed-denominator
    contract).
    """

    def __init__(
        self,
        *,
        canonicalize: bool = True,
        timeout: float = 600.0,
        raw_native_se3_drift: float = 0.011627,
    ) -> None:
        self._canonicalize = bool(canonicalize)
        self._timeout = float(timeout)
        self.metadata = SolverMetadata(
            solver_name="deepallo",
            family="plm_foundation",
            paradigm="ml_dl",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="PLM_Pretrained",
            leakage_clean_targets=get_leakage_clean_targets("deepallo"),
            hyperparameters={
                "R3_ca_compatible": False,
                "plm_model_id": "Rostlab/prot_bert_bfd",
                "mtl_weights": "prot-bert-deepallo-mtl.bin",
                "automl_model": "WeightedEnsemble_L3",
                "autogluon_version": "1.1.1",
                "pocket_to_residue": "max",
                "canonicalized_for_se3": self._canonicalize,
                "deterministic_alpha_sphere_volume": self._canonicalize,
                "raw_native_se3_drift": float(raw_native_se3_drift),
                "checkpoint_sha256": get_model_checkpoint_sha256("deepallo"),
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        residue_keys = [r.key for r in structure.residues]
        if n == 0:
            raise ValueError("Cannot run DeepAlloSolver on an empty structure.")

        max_atoms = max((len(atoms) for atoms in structure.heavy_atoms_by_idx), default=0)
        if structure.resolution_tier.value == "R3" or max_atoms <= 1:
            raise RuntimeError(
                "DeepAlloSolver requires all-atom heavy-atom geometry for fpocket; "
                "incompatible with R3 Cα-only structures."
            )

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        fpocket_bin = resolve_tool("fpocket")

        pockets_payload: list[dict[str, Any]] = []
        pocket_res_lists: list[list[int]] = []
        with tempfile.TemporaryDirectory(prefix="deepallo_fpocket_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "target.pdb"
            residue_map = write_cleaned_pdb(work_struct, pdb_path)
            residue_lookup = build_pdb_residue_lookup(residue_map)

            proc = subprocess.run(
                [str(fpocket_bin), "-f", str(pdb_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()[-500:]
                raise RuntimeError(f"fpocket failed with status {proc.returncode}: {detail}")

            out_dir = tmp / "target_out"
            info_path = out_dir / "target_info.txt"
            pockets_dir = out_dir / "pockets"
            if info_path.exists() and pockets_dir.exists():
                features_all = parse_fpocket_19_features(info_path.read_text(encoding="utf-8"))
                pocket_files = sorted(
                    pockets_dir.glob("pocket*_atm.pdb"),
                    key=lambda p: int(p.stem.replace("pocket", "").split("_")[0]),
                )
                for p_file in pocket_files:
                    p_num = int(p_file.stem.replace("pocket", "").split("_")[0])
                    if 1 <= p_num <= len(features_all):
                        res_idxs = parse_fpocket_pocket_residues(
                            p_file.read_text(encoding="utf-8"),
                            residue_lookup,
                        )
                        if res_idxs:
                            # Sort pocket residues canonically by (chain, auth_seq_id, ins_code, key)
                            # so mean embedding summation order is strictly permutation-invariant
                            # (prevents 1e-7 float rounding from flipping AutoGluon tree splits).
                            res_idxs_canon = sorted(
                                res_idxs,
                                key=lambda i: (
                                    work_struct.residues[i].chain,
                                    work_struct.residues[i].auth_seq_id,
                                    work_struct.residues[i].ins_code,
                                    work_struct.residues[i].key,
                                ),
                            )
                            feats_19 = list(features_all[p_num - 1])
                            if self._canonicalize:
                                pqr_file = pockets_dir / f"pocket{p_num}_vert.pqr"
                                if pqr_file.exists():
                                    feats_19[6] = deterministic_fpocket_volume(
                                        pqr_file.read_text(encoding="utf-8")
                                    )
                            pockets_payload.append(
                                {
                                    "pocket_id": p_num,
                                    "residue_indices": res_idxs_canon,
                                    "features_19": feats_19,
                                }
                            )
                            pocket_res_lists.append(res_idxs_canon)

        if not pockets_payload:
            scores = np.zeros(n, dtype=np.float64)
        else:
            chains = extract_canonical_chain_sequences(work_struct, replace_rare_with_x=True)
            payload = {
                "n_residues": n,
                "plm_model_id": "Rostlab/prot_bert_bfd",
                "mtl_weights_path": str(
                    ml_tool_path("models/deepallo/mtl/prot-bert-deepallo-mtl.bin")
                ),
                "automl_dir": str(ml_tool_path("models/deepallo/automl")),
                "chains": chains,
                "pockets": pockets_payload,
            }
            result = _run_python_worker(
                ml_env_python("ml_deepallo"),
                _DEEPALLO_WORKER_SCRIPT,
                payload,
                timeout=self._timeout,
                prefix="deepallo_ml_",
            )
            scores = project_pocket_scores_to_residues(
                n,
                result["pocket_probs"],
                pocket_res_lists,
            )

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=residue_keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


class CryptoBenchSolver:
    """``CryptoBench`` ``ESM2-3B`` + TF2 SavedModel cryptic-site solver (M4).

    Computes ``ESM2-3B`` (``bfloat16``) per-residue embeddings across all chains in
    canonical sequence order (using deterministic 1022-residue overlapping windows for
    chains longer than 1022 residues), frees the PyTorch model before loading the
    official OSF ``pz4a9/best_trained`` TF2 SavedModel (``compile=False``), and returns
    channel 1 (cryptic binding probability). Intrinsically SE(3)-invariant and R3
    Cα-compatible.
    """

    def __init__(
        self,
        *,
        canonicalize: bool = True,
        max_window: int = 1022,
        stride: int = 512,
        timeout: float = 900.0,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._canonicalize = bool(canonicalize)
        self._max_window = int(max_window)
        self._stride = int(stride)
        self._timeout = float(timeout)
        self.metadata = SolverMetadata(
            solver_name="cryptobench",
            family="plm_foundation",
            paradigm="ml_dl",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="CryptoBench_ApoHolo",
            leakage_clean_targets=get_leakage_clean_targets("cryptobench"),
            hyperparameters={
                "R3_ca_compatible": True,
                "plm_model_id": "facebook/esm2_t36_3B_UR50D",
                "esm_dtype": "bfloat16",
                "output_channel": 1,
                "output_channel_name": "cryptic_binding",
                "max_window_len": self._max_window,
                "window_stride": self._stride,
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": float(raw_native_se3_drift),
                "checkpoint_sha256": get_model_checkpoint_sha256("cryptobench"),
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        residue_keys = [r.key for r in structure.residues]
        if n == 0:
            raise ValueError("Cannot run CryptoBenchSolver on an empty structure.")

        chains = extract_canonical_chain_sequences(structure, replace_rare_with_x=True)
        chains_payload = [
            {
                "sequence": ch["sequence"],
                "windows": [
                    [s, e]
                    for s, e in compute_sliding_windows(
                        len(ch["sequence"]),
                        max_window=self._max_window,
                        stride=self._stride,
                    )
                ],
            }
            for ch in chains
        ]
        payload = {
            "plm_model_id": "facebook/esm2_t36_3B_UR50D",
            "saved_model_dir": str(ml_tool_path("models/cryptobench/best_trained")),
            "chains": chains_payload,
        }
        result = _run_python_worker(
            ml_env_python("ml_tf2"),
            _CRYPTOBENCH_WORKER_SCRIPT,
            payload,
            timeout=self._timeout,
            prefix="cryptobench_",
        )

        scores = np.zeros(n, dtype=np.float64)
        for ch, probs in zip(chains, result["chain_probs"]):
            if len(probs) != len(ch["orig_indices"]):
                raise RuntimeError(
                    f"CryptoBench length mismatch on chain {ch['chain']}: "
                    f"expected {len(ch['orig_indices'])}, got {len(probs)}"
                )
            for orig_idx, val in zip(ch["orig_indices"], probs):
                scores[int(orig_idx)] = float(val) if math.isfinite(float(val)) else 0.0

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=residue_keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


class IFSiteSolver:
    """``IFSite`` ``ESM-IF1`` + 40-model LightGBM ensemble solver (M4).

    Extracts 512-dim ``ESM-IF1`` (``esm_if1_gvp4_t16_142M_UR50``) per-residue structural
    embeddings across all chains in canonical order and computes the mean predicted
    binding probability across all 40 official LightGBM boosters
    (``.tools/repos/binding-sites/models/lgbm_if1_0..39.pkl``). Canonicalizes input
    coordinates to guarantee ``<= 1e-6`` SE(3)+permutation invariance, and reconstructs
    deterministic SE(3)-equivariant virtual ``N/C`` atoms from the Cα trace when
    backbone ``N`` or ``C`` atoms are absent (R3 Cα-only compatibility).
    """

    def __init__(
        self,
        *,
        canonicalize: bool = True,
        timeout: float = 600.0,
        raw_native_se3_drift: float = 0.116378,
    ) -> None:
        self._canonicalize = bool(canonicalize)
        self._timeout = float(timeout)
        self.metadata = SolverMetadata(
            solver_name="ifsite",
            family="plm_foundation",
            paradigm="ml_dl",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="PLM_Pretrained",
            leakage_clean_targets=get_leakage_clean_targets("ifsite"),
            hyperparameters={
                "R3_ca_compatible": True,
                "encoder": "esm_if1_gvp4_t16_142M_UR50",
                "n_lgbm_models": 40,
                "aggregation": "mean_ensemble_probability",
                "r3_virtual_nc_from_ca": True,
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": float(raw_native_se3_drift),
                "checkpoint_sha256": get_model_checkpoint_sha256("ifsite"),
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        residue_keys = [r.key for r in structure.residues]
        if n == 0:
            raise ValueError("Cannot run IFSiteSolver on an empty structure.")

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        chains = build_backbone_coords_per_chain(work_struct)
        payload = {
            "models_dir": str(ml_tool_path("repos/binding-sites/models")),
            "chains": [{"coords": ch["coords"]} for ch in chains],
        }
        result = _run_python_worker(
            ml_env_python("ml_torch"),
            _IFSITE_WORKER_SCRIPT,
            payload,
            timeout=self._timeout,
            prefix="ifsite_",
        )

        scores = np.zeros(n, dtype=np.float64)
        for ch, probs in zip(chains, result["chain_probs"]):
            if len(probs) != len(ch["orig_indices"]):
                raise RuntimeError(
                    f"IFSite length mismatch on chain {ch['chain']}: "
                    f"expected {len(ch['orig_indices'])}, got {len(probs)}"
                )
            for orig_idx, val in zip(ch["orig_indices"], probs):
                scores[int(orig_idx)] = float(val) if math.isfinite(float(val)) else 0.0

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=residue_keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


__all__ = [
    "THREE_TO_ONE",
    "AllostericSolver",
    "BindEmbed21Solver",
    "CryptoBenchSolver",
    "DeepAlloSolver",
    "IFSiteSolver",
    "build_backbone_coords_per_chain",
    "compute_sliding_windows",
    "deterministic_fpocket_volume",
    "extract_canonical_chain_sequences",
    "parse_fpocket_19_features",
    "parse_fpocket_pocket_residues",
    "project_pocket_scores_to_residues",
    "three_to_one",
]
