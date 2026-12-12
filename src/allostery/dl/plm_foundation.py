"""Protein Language Model (pLM) and Foundation Model Deep Learning Solvers.

Implements five Pure Deep Learning pLM baselines under the unified ``AllostericSolver``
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

Every external Python environment runs strictly inside a fresh
``tempfile.TemporaryDirectory()`` with ``cwd=tmpdir`` so zero scratch files leak.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np

from allostery._learned_shared import (
    THREE_TO_ONE,
    extract_canonical_chain_sequences,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_env_python,
    ml_tool_path,
    run_python_worker,
    three_to_one,
)
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle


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
        timeout: float = 600.0,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._canonicalize = bool(canonicalize)
        self._timeout = float(timeout)
        self.metadata = SolverMetadata(
            solver_name="bindembed21",
            family="plm_foundation",
            paradigm="ml_dl",
            taxonomy_group="deep_learning",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="PLM_Pretrained",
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
        timeout: float = 900.0,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._timeout = float(timeout)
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
        timeout: float = 900.0,
        raw_native_se3_drift: float = 0.0,
    ) -> None:
        self._task = str(task)
        self._model_size = str(model_size)
        self._timeout = float(timeout)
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
        timeout: float = 900.0,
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
                "R3_ca_compatible": True,
            },
            version="0.1.0",
        )


__all__ = [
    "THREE_TO_ONE",
    "AllostericSolver",
    "BindEmbed21Solver",
    "CryptoBenchSolver",
    "Seq2PocketCBSSolver",
    "Seq2PocketSolver",
    "UniSite1DSolver",
    "compute_sliding_windows",
    "extract_canonical_chain_sequences",
    "three_to_one",
]
