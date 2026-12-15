"""Protein Language Model (pLM) and Foundation Model Deep Learning Solvers.

Implements six Pure Deep Learning foundation baselines under the unified ``AllostericSolver``
contract (``paradigm="ml_dl"``, ``taxonomy_group="deep_learning"``, ``track="B"``,
``uses_external_ml=True``, ``uses_custom_graph=True``, ``uses_orthosteric_seed=False``):

1. :class:`BindEmbed21Solver` (``solver_name="bindembed21"``):
   Zero-MSA ``bindEmbed21DL`` 5-CNN ensemble over ``ProtT5-XL-UniRef50`` embeddings.
2. :class:`CryptoBenchSolver` (``solver_name="cryptobench"``):
   ``ESM2-3B`` (``facebook/esm2_t36_3B_UR50D``, ``bfloat16``) embeddings scored by the
   official OSF ``pz4a9/best_trained`` TF2 SavedModel with deterministic sliding windows.
3. :class:`UniSite1DSolver` (``solver_name="unisite_1d"``):
   ``ESM2-650M`` sequence-only Transformer DETR set-prediction detector.
4. :class:`Seq2PocketSolver` (``solver_name="seq2pocket"``):
   Fine-tuned ``ESM2-650M`` general binding-site predictor + 15 A Cα spatial smoother.
5. :class:`Seq2PocketCBSSolver` (``solver_name="seq2pocket_cbs"``):
   Fine-tuned ``ESM2-650M`` cryptic binding-site predictor + 15 A Cα spatial smoother.
6. :class:`AF2BindSolver` (``solver_name="af2bind"``; Gazizov et al., *Nature Methods* 2026,
   DOI ``10.1038/s41592-026-03011-2``): Zero-MSA AlphaFold2 ``model_1_ptm`` 20-bait pair
   representation + 10-fold ``hk.Linear(1)`` neural linear probe.

Every external Python environment runs strictly inside a fresh
``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir`` so zero scratch files leak.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery._learned_shared import (
    THREE_TO_ONE,
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    extract_canonical_chain_sequences,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_env_python,
    ml_tool_path,
    resolve_solver_timeout_sec,
    run_python_worker,
    three_to_one,
)
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier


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

class BindEmbed21Solver:
    """Zero-MSA ``bindEmbed21DL`` 5-CNN ensemble over ``ProtT5-XL`` embeddings.

    Extracts channel 2 (``small_molecule``) per-residue binding probabilities averaged
    across ``checkpoint1.pt``..``checkpoint5.pt`` from ``.tools/repos/bindPredict``.
    Operates purely from canonical per-chain residue sequences, making it intrinsically
    SE(3)-invariant (drift ``0.0``) and fully R3 Cα-compatible.
    """

    def __init__(
        self,
        *,
        canonicalize: bool = True,
        timeout: float | None = None,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._canonicalize = bool(canonicalize)
        self._timeout = float(timeout) if timeout is not None else None
        self.metadata = SolverMetadata(
            solver_name="bindembed21",
            family="plm_foundation",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="PLM_ProtT5_BioLiP_DevSet1014",
            leakage_clean_targets=get_leakage_clean_targets("bindembed21"),
            r3_policy="sequence_only",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=float(raw_native_se3_drift),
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
        result = run_python_worker(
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


class CryptoBenchSolver:
    """``CryptoBench`` ``ESM2-3B`` + TF2 SavedModel cryptic-site solver.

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
        timeout: float | None = None,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._canonicalize = bool(canonicalize)
        self._max_window = int(max_window)
        self._stride = int(stride)
        self._timeout = float(timeout) if timeout is not None else None
        self.metadata = SolverMetadata(
            solver_name="cryptobench",
            family="plm_foundation",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="CryptoBench_ApoHolo",
            leakage_clean_targets=get_leakage_clean_targets("cryptobench"),
            r3_policy="sequence_only",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=float(raw_native_se3_drift),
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
        result = run_python_worker(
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


_UNISITE_1D_WORKER_SCRIPT = r"""
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.utils.cpp_extension as _ce
import torch.utils.file_baton as _fb

if not hasattr(_ce, "FileBaton"):
    _ce.FileBaton = _fb.FileBaton

import rdkit.Chem.Draw as _rdraw
if not hasattr(_rdraw, "mplCanvas"):
    _rdraw.mplCanvas = types.ModuleType("mplCanvas")
    _rdraw.mplCanvas.Canvas = object

_tc = types.ModuleType("torch_cluster")
_tc.knn_graph = lambda *a, **kw: None
_tc.radius_graph = lambda *a, **kw: None
sys.modules["torch_cluster"] = _tc

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
sys.path.insert(0, payload["repo_root"])
sys.path.insert(0, str(Path(payload["repo_root"]) / "tutorial"))

import esm  # noqa: E402
from unisite.data import residue_constants  # noqa: E402
from unisite.model import detector  # noqa: E402

torch.set_num_threads(1)
esm_model, alphabet = esm.pretrained.load_model_and_alphabet(payload["esm_path"])
esm_model.eval()
batch_converter = alphabet.get_batch_converter()

model_conf = SimpleNamespace(
    node_embed_size=256,
    num_queries=32,
    num_classes=1,
    no_heads=8,
    dropout=0.1,
    aux_loss=True,
    model_type="seq_only",
    enc_layers=6,
    gearnet_weight="",
    dec_layers=6,
    dim_feedforward=1024,
    embed=SimpleNamespace(index_embed_size=32, aatype_embed_size=64),
)
net = detector.DetectorNetwork(model_conf)
ckpt = torch.load(payload["ckpt_path"], map_location="cpu", weights_only=False)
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

chain_probs = []
restypes = residue_constants.restypes
for ch in payload["chains"]:
    seq = ch["sequence"]
    L = len(seq)
    if L == 0:
        chain_probs.append([])
        continue
    seq_x = [r if r in restypes else "X" for r in seq]
    aatype = torch.tensor([residue_constants.restype_order_with_x[r] for r in seq_x], dtype=torch.long).unsqueeze(0)
    seq_idx = (torch.arange(L, dtype=torch.long) + 1).unsqueeze(0)
    res_mask = torch.ones((1, L), dtype=torch.bool)
    esm_emb = _embed_seq(seq).unsqueeze(0)
    feats = {
        "aatype": aatype,
        "seq_idx": seq_idx,
        "res_mask": res_mask,
        "esm_embed": esm_emb,
        "length": [L],
    }
    with torch.no_grad():
        out = net(feats)
        cls_p = out["pred_logits"][0].softmax(-1)[:, 0]
        mask_p = out["pred_masks"][0][:, :L].sigmoid()
        res_p = (cls_p[:, None] * mask_p).max(dim=0).values.cpu().numpy()
    chain_probs.append([float(v) for v in res_p])

out_path.write_text(json.dumps({"chain_probs": chain_probs}), encoding="utf-8")
"""

_SEQ2POCKET_WORKER_SCRIPT = r"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers.models.esm.modeling_esm as _esm_mod

if not hasattr(_esm_mod, "RotaryEmbedding") and hasattr(_esm_mod, "EsmRotaryEmbedding"):
    _esm_mod.RotaryEmbedding = _esm_mod.EsmRotaryEmbedding

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
sys.path.insert(0, payload["repo_root"])
sys.path.insert(0, str(Path(payload["repo_root"]) / "tutorial"))

import run_seq2pocket as s2p  # noqa: E402
from finetuning_utils import FinetuneESM  # noqa: E402, F401
from run_seq2pocket import CryptoBenchClassifier  # noqa: E402, F401

torch.set_num_threads(1)
device = torch.device("cpu")
tokenizer, gbs_model, esm_standalone, smoother = s2p.load_models(
    payload["task"],
    payload["model_size"],
    Path(payload["models_dir"]),
    device,
    use_smoother=True,
)
gbs_model = gbs_model.float()
gbs_model.eval()
esm_standalone.eval()
# Enforce deterministic eval() mode (no stochastic inference dropout)
smoother.eval()

def _predict_unpadded(seq_str, model, tok, dev):
    # Mathematically identical to s2p.compute_prediction without 1024-token <pad> waste
    out_all = []
    max_len = int(getattr(s2p, "SEQUENCE_MAX_LENGTH", 1022))
    for i in range(0, len(seq_str), max_len):
        chunk = seq_str[i : i + max_len]
        enc = tok(chunk, truncation=True, max_length=max_len + 2, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            out = model(enc)
        if isinstance(out, tuple):
            out = out[0]
        out = out.squeeze(0)[enc["attention_mask"].squeeze(0).bool()][1:-1]
        out_all.extend(torch.sigmoid(out).detach().cpu().float().numpy())
    return np.asarray(out_all, dtype=np.float64).ravel()


chain_probs = []
for ch in payload["chains"]:
    seq = ch["sequence"]
    coords = np.asarray(ch["ca_coords"], dtype=np.float32)
    L = len(seq)
    if L == 0:
        chain_probs.append([])
        continue
    probs = _predict_unpadded(seq, gbs_model, tokenizer, device)
    emb = np.asarray(s2p.generate_embedding(seq, esm_standalone, tokenizer, device), dtype=np.float32)
    dist_mat = s2p.compute_distance_matrix(coords)

    # Smooth probabilities for residues within 15 A of any predicted positive residue
    thr = float(getattr(s2p, "DECISION_THRESHOLD", 0.7))
    pos_idx = np.where(probs > thr)[0]
    out_p = probs.copy()
    if pos_idx.size > 0:
        for i in range(L):
            if probs[i] > thr:
                continue
            close_pos = [j for j in pos_idx if dist_mat[i, j] < float(s2p.POSITIVE_DIST_THR)]
            if not close_pos:
                continue
            surrounding = emb[close_pos].mean(axis=0)
            concat = torch.tensor(
                np.concatenate([emb[i], surrounding]),
                dtype=torch.float32,
                device=device,
            )
            with torch.no_grad():
                p_sm = float(torch.sigmoid(smoother(concat).squeeze()).item())
            if p_sm > out_p[i]:
                out_p[i] = p_sm
    chain_probs.append([float(v) for v in out_p])

out_path.write_text(json.dumps({"chain_probs": chain_probs}), encoding="utf-8")
"""


class UniSite1DSolver:
    """Pure Deep Learning: UniSite-1D sequence-only end-to-end set-prediction detector (Fan et al., NeurIPS 2025 Spotlight)."""

    def __init__(
        self,
        *,
        timeout: float | None = None,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._timeout = float(timeout) if timeout is not None else None
        self.metadata = SolverMetadata(
            solver_name="unisite_1d",
            family="plm_foundation",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="UniSite_DS_UniProt_CrossStructure",
            leakage_clean_targets=get_leakage_clean_targets("unisite_1d"),
            r3_policy="sequence_only",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "architecture": "Transformer_DETR_11.8M",
                "checkpoint": "uniste_1d_all.pth",
                "esm_model": "esm2_t33_650M_UR50D",
                "num_queries": 32,
                "residue_aggregation": "max_query_cls_prob_times_mask_prob",
                "checkpoint_sha256": get_model_checkpoint_sha256("unisite_1d"),
                "R3_ca_compatible": True,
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
            raise ValueError("Cannot run UniSite1DSolver on an empty structure.")

        chains = extract_canonical_chain_sequences(structure, replace_rare_with_x=True)
        payload = {
            "repo_root": str(ml_tool_path("repos/unisite")),
            "ckpt_path": str(ml_tool_path("models/unisite/uniste_1d_all.pth")),
            "esm_path": str(
                ml_tool_path("models/torch_cache/hub/checkpoints/esm2_t33_650M_UR50D.pt")
            ),
            "chains": [{"sequence": ch["sequence"]} for ch in chains],
        }
        result = run_python_worker(
            ml_env_python("ml_torch"),
            _UNISITE_1D_WORKER_SCRIPT,
            payload,
            extra_env={"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"},
            timeout=self._timeout,
            prefix="unisite1d_",
        )

        scores = np.zeros(n, dtype=np.float64)
        for ch, probs in zip(chains, result["chain_probs"]):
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


class Seq2PocketSolver:
    """Pure Deep Learning: Seq2Pocket fine-tuned ESM-2 + 15 A CA spatial smoother (Skrhak et al., Bioinformatics 2026)."""

    def __init__(
        self,
        *,
        task: str = "gbs",
        model_size: str = "650M",
        timeout: float | None = None,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._task = str(task)
        self._model_size = str(model_size)
        self._timeout = float(timeout) if timeout is not None else None
        self.metadata = SolverMetadata(
            solver_name="seq2pocket",
            family="plm_foundation",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="scPDB_enhanced_CryptoBench_Seq2Pocket",
            leakage_clean_targets=get_leakage_clean_targets("seq2pocket"),
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "task": self._task,
                "model_size": self._model_size,
                "smoother_radius_A": 15.0,
                "smoother_eval_mode": True,
                "checkpoint_sha256": get_model_checkpoint_sha256("seq2pocket"),
                "R3_ca_compatible": True,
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
            raise ValueError("Cannot run Seq2PocketSolver on an empty structure.")

        chains = extract_canonical_chain_sequences(structure, replace_rare_with_x=True)
        chains_payload = [
            {
                "sequence": ch["sequence"],
                "ca_coords": [
                    [float(c) for c in structure.ca_coords[int(idx)]]
                    for idx in ch["orig_indices"]
                ],
            }
            for ch in chains
        ]
        payload = {
            "repo_root": str(ml_tool_path("repos/seq2pocket")),
            "models_dir": str(ml_tool_path("models/seq2pocket")),
            "task": self._task,
            "model_size": self._model_size,
            "chains": chains_payload,
        }
        result = run_python_worker(
            ml_env_python("ml_deepallo"),
            _SEQ2POCKET_WORKER_SCRIPT,
            payload,
            extra_env={"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"},
            timeout=self._timeout,
            prefix="seq2pocket_",
        )

        scores = np.zeros(n, dtype=np.float64)
        for ch, probs in zip(chains, result["chain_probs"]):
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


class Seq2PocketCBSSolver(Seq2PocketSolver):
    """Pure Deep Learning: Seq2Pocket Cryptic Binding Site (CBS) fine-tuned ESM-2 + 15 A CA spatial smoother."""

    def __init__(
        self,
        *,
        model_size: str = "650M",
        timeout: float | None = None,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        super().__init__(
            task="cbs",
            model_size=model_size,
            timeout=timeout,
            raw_native_se3_drift=raw_native_se3_drift,
        )
        self.metadata = SolverMetadata(
            solver_name="seq2pocket_cbs",
            family="plm_foundation",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="CryptoBench_ApoHolo_Seq2Pocket_CBS",
            leakage_clean_targets=get_leakage_clean_targets("seq2pocket_cbs"),
            r3_policy="native_ca",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "task": "cbs",
                "model_size": self._model_size,
                "smoother_radius_A": 15.0,
                "smoother_eval_mode": True,
                "checkpoint_sha256": get_model_checkpoint_sha256("seq2pocket_cbs"),
                "R3_ca_compatible": True,
            },
            version="0.1.0",
        )


# ---------------------------------------------------------------------------
# 6. AF2BindSolver (Pure Deep Learning: Zero-MSA AF2 20-bait + hk.Linear(1))
# ---------------------------------------------------------------------------

_AF2BIND_CHAIN_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_AF2BIND_BACKBONE_ORDER: dict[str, int] = {"N": 0, "CA": 1, "C": 2, "O": 3, "CB": 4}


def _write_af2bind_sequential_pdb(
    structure: CleanedStructure,
    pdb_path: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Write canonical sequential-resseq PDB for ColabDesign/AF2BIND and return ``(residue_map, pdb_chains)``."""
    n = len(structure.residues)
    ordered_indices = sorted(
        range(n),
        key=lambda i: (
            structure.residues[i].chain,
            structure.residues[i].auth_seq_id,
            structure.residues[i].ins_code,
            structure.residues[i].key,
        ),
    )
    unique_chains = sorted({structure.residues[i].chain for i in ordered_indices})
    chain_map: dict[str, str] = {}
    used_chars: set[str] = set()
    for ch in unique_chains:
        if len(ch) == 1 and ch in _AF2BIND_CHAIN_ALPHABET and ch not in used_chars:
            chain_map[ch] = ch
            used_chars.add(ch)
    for ch in unique_chains:
        if ch in chain_map:
            continue
        assigned = next((c for c in _AF2BIND_CHAIN_ALPHABET if c not in used_chars), None)
        if assigned is None:
            raise ValueError(f"Too many distinct chains ({len(unique_chains)}) for PDB format")
        chain_map[ch] = assigned
        used_chars.add(assigned)

    lines: list[str] = []
    residue_map: list[dict[str, Any]] = []
    next_seq: dict[str, int] = {}
    atom_serial = 1
    prev_chain: str | None = None
    prev_comp = ""
    prev_resseq = 0

    for orig_idx in ordered_indices:
        res = structure.residues[orig_idx]
        pdb_chain = chain_map[res.chain]
        comp = res.comp.strip().upper()[:3]
        if prev_chain is not None and pdb_chain != prev_chain:
            lines.append(f"TER   {atom_serial % 100000:5d}      {prev_comp:>3s} {prev_chain:1s}{prev_resseq:4d} ")
            atom_serial += 1

        resseq = next_seq.get(pdb_chain, 1)
        next_seq[pdb_chain] = resseq + 1

        atoms = list(structure.heavy_atoms_by_idx[orig_idx])
        if not atoms:
            atoms = [("CA", "C", np.asarray(structure.ca_coords[orig_idx], dtype=np.float64))]
        norm_atoms: list[tuple[str, str, np.ndarray]] = []
        for atom_name, elem, xyz in atoms:
            aname = atom_name.strip().upper()[:4]
            el = (elem.strip().upper() or aname[:1])[:2]
            if comp == "MET" and aname == "SE":
                aname = "SD"
                el = "S"
            norm_atoms.append((aname, el, xyz))
        norm_atoms.sort(key=lambda item: (_AF2BIND_BACKBONE_ORDER.get(item[0], 100), item[0]))

        for aname, el, xyz in norm_atoms:
            if len(aname) == 4:
                afield = aname
            elif len(el) == 2 and aname.startswith(el):
                afield = f"{aname:<4s}"
            else:
                afield = f" {aname:<3s}"
            lines.append(
                f"ATOM  {atom_serial % 100000:5d} {afield} {comp:>3s} {pdb_chain:1s}"
                f"{resseq:4d}    {float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
                f"  1.00  0.00          {el:>2s}  "
            )
            atom_serial += 1

        residue_map.append(
            {
                "pdb_chain": pdb_chain,
                "resseq": resseq,
                "icode": "",
                "idx": orig_idx,
                "key": res.key,
                "comp": comp,
                "orig_chain": res.chain,
                "auth_seq_id": res.auth_seq_id,
            }
        )
        prev_chain = pdb_chain
        prev_comp = comp
        prev_resseq = resseq

    if prev_chain is not None:
        lines.append(f"TER   {atom_serial % 100000:5d}      {prev_comp:>3s} {prev_chain:1s}{prev_resseq:4d} ")
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pdb_chains = [chain_map[ch] for ch in unique_chains]
    return residue_map, pdb_chains


_AF2BIND_WORKER_SCRIPT = r"""
import json
import os
import pickle
import random
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np
from colabdesign import clear_mem, mk_afdesign_model
from scipy.special import expit as sigmoid

pdb_path = Path(sys.argv[1])
chains_csv = sys.argv[2]
af_params_dir = Path(sys.argv[3])
af2bind_params_dir = Path(sys.argv[4])
max_joint_residues = int(sys.argv[5])
mask_sidechains = sys.argv[6] == "1"
out_json = Path(sys.argv[7])


class ParamsUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("jax._src.array", "_reconstruct_array"):
            def reconstruct_array(fun, args, arr_state, aval_state):
                x = fun(*args)
                x.__setstate__(arr_state)
                return x
            return reconstruct_array
        return super().find_class(module, name)


def _score_outputs_10fold(outputs: dict, mask_sc: bool) -> np.ndarray:
    pair_A = np.asarray(outputs["representations"]["pair"][:-20, -20:], dtype=np.float64)
    pair_B = np.asarray(outputs["representations"]["pair"][-20:, :-20].swapaxes(0, 1), dtype=np.float64)
    pair_A = pair_A.reshape(pair_A.shape[0], -1)
    pair_B = pair_B.reshape(pair_B.shape[0], -1)
    x_raw = np.concatenate([pair_A, pair_B], axis=-1)

    fold_preds = []
    for fold_seed in range(10):
        if mask_sc:
            model_type = f"split_nosc_pair_A_split_nosc_pair_B_{fold_seed}"
        else:
            model_type = f"split_pair_A_split_pair_B_{fold_seed}"
        pkl_path = af2bind_params_dir / "attempt_7_2k_lam0-03" / f"{model_type}.pickle"
        with pkl_path.open("rb") as fh:
            params_ = ParamsUnpickler(fh).load()
        params_ = dict(**params_["~"], **params_["linear"])
        p = jax.tree_util.tree_map(lambda arr: np.asarray(arr, dtype=np.float64), params_)

        x = (x_raw - p["mean"]) / p["std"]
        x = (x * p["w"][:, 0]) + (p["b"] / x.shape[-1])
        p_bind_aa = x.reshape(x.shape[0], 2, 20, -1).sum((1, 3))
        p_bind = sigmoid(p_bind_aa.sum(-1))
        fold_preds.append(p_bind)

    return np.mean(fold_preds, axis=0)


def _run_for_chain_spec(chain_spec: str) -> list[dict]:
    clear_mem()
    random.seed(0)
    np.random.seed(0)
    af_model = mk_afdesign_model(
        protocol="binder",
        debug=True,
        data_dir=str(af_params_dir),
    )
    af_model.prep_inputs(
        pdb_filename=str(pdb_path),
        chain=chain_spec,
        binder_len=20,
        rm_target_sc=mask_sidechains,
        rm_target_seq=False,
    )
    af_model.restart(seed=0)
    r_idx = af_model._inputs["residue_index"][-20] + (1 + np.arange(20)) * 50
    af_model._inputs["residue_index"][-20:] = r_idx.flatten()
    af_model.set_seq("ACDEFGHIKLMNPQRSTVWY")
    af_model.predict(models=[0], num_recycles=0, seed=0, dropout=False, verbose=False)

    probs = _score_outputs_10fold(af_model.aux["debug"]["outputs"], mask_sidechains)
    L = int(af_model._target_len)
    res_ids = af_model._pdb["idx"]["residue"][:L]
    ch_ids = af_model._pdb["idx"]["chain"][:L]
    rows = []
    for i in range(L):
        rows.append(
            {
                "chain": str(ch_ids[i]).strip(),
                "resseq": int(res_ids[i]),
                "score": float(probs[i]),
            }
        )
    return rows


# Count total CA atoms to decide joint vs per-chain mode
n_ca = sum(
    1
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if line.startswith("ATOM  ") and line[12:16].strip() == "CA"
)
chain_list = [c.strip() for c in chains_csv.split(",") if c.strip()]

mode_used = "joint"
records = []
if len(chain_list) <= 1 or n_ca <= max_joint_residues:
    try:
        records = _run_for_chain_spec(",".join(chain_list))
    except Exception as exc:
        if len(chain_list) > 1 and ("RESOURCE_EXHAUSTED" in str(exc) or "out of memory" in str(exc).lower()):
            mode_used = "per_chain_oom_fallback"
            records = []
            for ch in chain_list:
                records.extend(_run_for_chain_spec(ch))
        else:
            raise
else:
    mode_used = "per_chain_length_guard"
    for ch in chain_list:
        records.extend(_run_for_chain_spec(ch))

out_json.write_text(
    json.dumps({"mode": mode_used, "n_residues": len(records), "residues": records}),
    encoding="utf-8",
)
"""


def parse_af2bind_payload(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Map AF2BIND JSON per-residue probabilities back to canonical ``structure.residues`` order."""
    scores = np.zeros(n_residues, dtype=np.float64)
    lookup = build_pdb_residue_lookup(residue_map)
    for row in payload.get("residues") or []:
        ch = str(row.get("chain", "")).strip()
        try:
            rs = int(row.get("resseq"))
            val = float(row.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        orig_idx = lookup.get((ch, rs, ""))
        if orig_idx is not None:
            scores[orig_idx] = val
    return np.where(np.isfinite(scores), scores, 0.0)


def _default_af2bind_remote_root() -> Path:
    env_root = os.environ.get("ALLOSTERY_REMOTE_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return Path.home() / "allosteric-sites-remote"


class AF2BindSolver(AllostericSolver):
    """Pure Deep Learning: AF2BIND zero-MSA 20-bait AF2 pair-rep + 10-fold ``hk.Linear(1)`` probe."""

    def __init__(
        self,
        *,
        af2bind_python: Path | None = None,
        af_params_dir: Path | None = None,
        af2bind_params_dir: Path | None = None,
        jax_cache_dir: Path | None = None,
        mask_sidechains: bool = True,
        max_joint_residues: int = 1200,
        canonicalize: bool = True,
        timeout_sec: float | None = None,
    ) -> None:
        remote_root = _default_af2bind_remote_root()
        env_py = os.environ.get("AF2BIND_PYTHON")
        self._python_exe = af2bind_python or (
            Path(env_py).expanduser() if env_py else remote_root / "envs" / "af2bind" / "bin" / "python"
        )
        self._af_params_dir = af_params_dir or (remote_root / "checkpoints" / "alphafold_params")
        self._af2bind_params_dir = af2bind_params_dir or (remote_root / "checkpoints" / "af2bind_params")
        self._jax_cache_dir = jax_cache_dir or (remote_root / "cache" / "af2bind_jax_cache")
        self._mask_sidechains = bool(mask_sidechains)
        self._max_joint_residues = int(max_joint_residues)
        self._canonicalize = bool(canonicalize)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="af2bind",
            family="structure_foundation",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            hybrid_subtype=None,
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="AF2BIND_BindingMOAD_2k_ZeroMSA_AF2_model_1_ptm",
            leakage_clean_targets=get_leakage_clean_targets("af2bind"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            hyperparameters={
                "tool": "sokrypton/AF2BIND (ColabDesign 1.1.1 + AlphaFold2 model_1_ptm + 10-fold hk.Linear(1))",
                "citation": "Gazizov et al. (2026), Nature Methods, DOI: 10.1038/s41592-026-03011-2",
                "d2_classification_note": (
                    "Pure deep_learning per D2: head is 1-layer neural linear probe "
                    "(jax.nn.sigmoid(hk.Linear(1)(x)) trained via optax + L2) on frozen zero-MSA AF2 pair reps."
                ),
                "mask_sidechains": self._mask_sidechains,
                "mask_sequence": False,
                "bait_sequence": "ACDEFGHIKLMNPQRSTVWY",
                "ensemble_folds": 10,
                "af2_deterministic_flags": {
                    "models": [0],
                    "seed": 0,
                    "dropout": False,
                    "xla_gpu_deterministic_ops": True,
                    "jax_persistent_compilation_cache": True,
                },
                "max_joint_residues": self._max_joint_residues,
                "canonicalized_for_se3": self._canonicalize,
                "checkpoint_sha256": get_model_checkpoint_sha256("af2bind"),
                "r3_compatible": False,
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
        if n == 0:
            raise ValueError("AF2BindSolver requires a non-empty CleanedStructure.")
        max_atoms = max((len(atoms) for atoms in structure.heavy_atoms_by_idx), default=0)
        if structure.resolution_tier == ResolutionTier.R3 or max_atoms <= 1:
            raise RuntimeError(
                "AF2BindSolver requires backbone heavy-atom coordinates for AlphaFold2 templates "
                "(Tier R1/R2); Tier R3 C-alpha-only structures are unsupported."
            )

        if not self._python_exe.exists():
            raise FileNotFoundError(
                f"AF2BIND Python environment not found at {self._python_exe}. "
                "Provision ~/allosteric-sites-remote/envs/af2bind on Linux/CUDA (lab-pro6000)."
            )
        if not (self._af_params_dir / "params_model_1_ptm.npz").exists():
            raise FileNotFoundError(
                f"AlphaFold2 params_model_1_ptm.npz not found in {self._af_params_dir}."
            )
        probe_dir = self._af2bind_params_dir / "attempt_7_2k_lam0-03"
        if not probe_dir.exists():
            raise FileNotFoundError(
                f"AF2BIND 10-fold linear probe directory not found at {probe_dir}."
            )

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        self._jax_cache_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        xla_flags = env.get("XLA_FLAGS", "").strip()
        if "--xla_gpu_deterministic_ops=true" not in xla_flags:
            env["XLA_FLAGS"] = f"{xla_flags} --xla_gpu_deterministic_ops=true".strip()
        env["JAX_COMPILATION_CACHE_DIR"] = str(self._jax_cache_dir)
        env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
        env["PYTHONHASHSEED"] = "0"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"

        with tempfile.TemporaryDirectory(prefix="af2bind_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "target.pdb"
            worker_py = tmp / "run_af2bind.py"
            out_json = tmp / "af2bind_out.json"
            residue_map, pdb_chains = _write_af2bind_sequential_pdb(work_struct, pdb_path)
            worker_py.write_text(_AF2BIND_WORKER_SCRIPT, encoding="utf-8")

            proc = subprocess.run(
                [
                    str(self._python_exe),
                    str(worker_py),
                    str(pdb_path),
                    ",".join(pdb_chains),
                    str(self._af_params_dir),
                    str(self._af2bind_params_dir),
                    str(self._max_joint_residues),
                    "1" if self._mask_sidechains else "0",
                    str(out_json),
                ],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"AF2BIND worker failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[-800:]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores = parse_af2bind_payload(payload, residue_map, n)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


__all__ = [
    "THREE_TO_ONE",
    "AF2BindSolver",
    "AllostericSolver",
    "BindEmbed21Solver",
    "CryptoBenchSolver",
    "Seq2PocketCBSSolver",
    "Seq2PocketSolver",
    "UniSite1DSolver",
    "compute_sliding_windows",
    "extract_canonical_chain_sequences",
    "parse_af2bind_payload",
    "three_to_one",
]
