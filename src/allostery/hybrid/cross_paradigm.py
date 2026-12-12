"""Quarantined Cross-Paradigm Reference Solvers.

Implements four cross-paradigm reference baselines that combine classical biophysical
primitives (FPocket Voronoi geometry, ProDy ANM perturbation, or OpenMM normal modes)
with supervised machine learning or deep-learning foundation encoders:

1. :class:`AlloPredSolver` (``allopred``, Greener & Sternberg 2015):
   FPocket + ProDy ANM perturbation + SVM-light classifier (requires orthosteric seed).
2. :class:`DeepAlloSolver` (``deepallo``, Khokhar et al. 2025):
   FPocket 19 geometric descriptors + fine-tuned ``ProtBert-BFD`` + AutoGluon 1.1.1
   ``WeightedEnsemble_L3``.
3. :class:`IFSiteSolver` (``ifsite``):
   ``ESM-IF1`` structural encoder + 40-model LightGBM ensemble.
4. :class:`COVIBPaperFaithfulSolver` (``covib_allatom_zigzag_fpocket``, Szalai et al. 2026):
   Quarantined post-mortem OpenMM Lanczos HVP + ZIG-ZAG flexing + FPocket PLS Pocket Score
   pipeline (excluded from the pure-classical registry).

Every external subprocess runs strictly inside ``tempfile.TemporaryDirectory()`` with
``cwd=tmpdir`` so zero scratch files leak.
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
from scipy.linalg import eigh

from allostery._learned_shared import (
    REPO_ROOT,
    biophys_python_path,
    build_pdb_residue_lookup,
    canonical_permutation,
    canonicalize_se3_structure,
    extract_canonical_chain_sequences,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    resolve_orthosteric_indices,
    resolve_tool,
    run_python_worker,
    structure_coord_hash,
    write_cleaned_pdb,
)
from allostery.interface import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

# Exact AlloPred (Greener & Sternberg 2015) training-set min/max normalization ranges
# from .tools/repos/allopred/run_allopred.py lines 217-223.
_ALLOPRED_SVM_FEATURES: tuple[tuple[str, str], ...] = (
    ("Number of Alpha Spheres :_r", "raw"),
    ("E_200", "ranked"),
    ("Score :_r", "raw"),
    ("E_all", "ranked"),
    ("dist_to_active_r", "raw"),
    ("pocket_size_r", "raw"),
    ("fpocket_rank_r", "raw"),
)
_ALLOPRED_FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "Number of Alpha Spheres :_r": (36.0, 2276.0),
    "Score :_r": (-6.782, 70.118),
    "dist_to_active_r": (0.1, 110.6),
    "pocket_size_r": (2.0, 275.0),
    "fpocket_rank_r": (0.0, 83.0),
}

# Self-contained Python 3 driver executed inside .tools/envs/biophys/bin/python
# to run exact official AlloPred ProDy NMA perturbation + feature extraction + svm_classify.
_ALLOPRED_DRIVER_SCRIPT = r"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as _sla

# Mechanical shim #1: ProDy 2.4.1 passes deprecated turbo/eigvals kwargs to scipy.linalg.eigh
_orig_eigh = _sla.eigh


def _compat_eigh(a, b=None, lower=True, eigvals_only=False, overwrite_a=False,
                 overwrite_b=False, turbo=True, eigvals=None, type=1,
                 check_finite=True, subset_by_index=None, subset_by_value=None,
                 driver=None):
    if eigvals is not None and subset_by_index is None:
        subset_by_index = eigvals
    return _orig_eigh(
        a, b=b, lower=lower, eigvals_only=eigvals_only,
        overwrite_a=overwrite_a, overwrite_b=overwrite_b, type=type,
        check_finite=check_finite, subset_by_index=subset_by_index,
        subset_by_value=subset_by_value, driver=driver,
    )


_sla.eigh = _compat_eigh

allopred_repo = Path(sys.argv[1]).resolve()
svm_classify_bin = Path(sys.argv[2]).resolve()
input_prefix = sys.argv[3]
act_res_filepath = Path(sys.argv[4]).resolve()
out_json_path = Path(sys.argv[5]).resolve()

sys.path.insert(0, str(allopred_repo))

from prody import ANM, confProDy, parsePDB, sliceModel  # noqa: E402
from functions.nma_methods import GammaResidue, quantify_difference  # noqa: E402
from functions.pocket_methods import count_pockets, extract_info  # noqa: E402

confProDy(verbosity="none")

SPRING_FRAC = 1.5
NMA_CUTOFF = 15

pdb_file = f"{input_prefix}.pdb"
pro = parsePDB(pdb_file)
calphas = pro.select("calpha")
if calphas is None or calphas.numAtoms() == 0:
    out_json_path.write_text(json.dumps({"pocket_svm_scores": [], "pocket_residue_triples": []}), encoding="utf-8")
    sys.exit(0)

act_res_text = act_res_filepath.read_text(encoding="utf-8").strip()
active_res = [tok.strip() for tok in act_res_text.split(",") if tok.strip()]
act_sel_list = []
for tok in active_res:
    parts = tok.split(":")
    if len(parts) == 2:
        rnum_str, ch_str = parts[0].strip(), parts[1].strip()
        if rnum_str.startswith("-"):
            act_sel_list.append(f"(chain {ch_str} and resnum `{rnum_str}`)")
        else:
            act_sel_list.append(f"(chain {ch_str} and resnum {rnum_str})")

if not act_sel_list:
    out_json_path.write_text(json.dumps({"pocket_svm_scores": [], "pocket_residue_triples": []}), encoding="utf-8")
    sys.exit(0)

act_selector = " or ".join(act_sel_list)
act_sel = calphas.select(act_selector)
if act_sel is None or act_sel.numAtoms() == 0:
    out_json_path.write_text(json.dumps({"pocket_svm_scores": [], "pocket_residue_triples": []}), encoding="utf-8")
    sys.exit(0)
act_res_indices = list(dict.fromkeys(int(x) for x in act_sel.getResindices()))

pocket_count = count_pockets("", input_prefix)
if pocket_count == 0:
    out_json_path.write_text(json.dumps({"pocket_svm_scores": [], "pocket_residue_triples": []}), encoding="utf-8")
    sys.exit(0)

pocket_info_list = [
    "Score :",
    "Druggability Score :",
    "Number of Alpha Spheres :",
    "Total SASA :",
    "Polar SASA :",
    "Apolar SASA :",
    "Volume :",
    "Mean local hydrophobic density :",
    "Mean alpha sphere radius :",
    "Mean alp. sph. solvent access :",
    "Apolar alpha sphere proportion :",
    "Hydrophobicity score:",
    "Volume score:",
    "Polarity score:",
    "Charge score :",
    "Proportion of polar atoms:",
    "Alpha sphere density :",
    "Cent. of mass - Alpha Sphere max dist:",
    "Flexibility :",
]
pockets_info = extract_info("", input_prefix, pocket_info_list)

# Build fast (chain, resnum, icode) -> prody resindex lookup on calphas
ca_resindices = calphas.getResindices()
ca_chains = calphas.getChids()
ca_resnums = calphas.getResnums()
ca_icodes = calphas.getIcodes()
ca_coords = calphas.getCoords()
resindex_to_coord = {int(ri): ca_coords[i] for i, ri in enumerate(ca_resindices)}
triple_to_resindex = {}
for i in range(len(ca_resindices)):
    ch = str(ca_chains[i]).strip()
    rn = int(ca_resnums[i])
    ic = str(ca_icodes[i]).strip()
    triple_to_resindex[(ch, rn, ic)] = int(ca_resindices[i])

# Mechanical shim #2: fpocket 4.x uses 1-indexed pocket1_atm.pdb..pocketN_atm.pdb
pockets_dir = Path(f"{input_prefix}_out") / "pockets"
pockets_res = {}
pocket_residue_triples = []
for pocket_no in range(pocket_count):
    cand_1idx = pockets_dir / f"pocket{pocket_no + 1}_atm.pdb"
    cand_0idx = pockets_dir / f"pocket{pocket_no}_atm.pdb"
    pfile = cand_1idx if cand_1idx.exists() else cand_0idx
    res_indices = []
    seen_ri = set()
    triples = []
    seen_triples = set()
    if pfile.exists():
        for line in pfile.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.startswith("ATOM  ") or len(line) < 27:
                continue
            ch = line[21].strip()
            rnum_s = line[22:26].strip()
            ic = line[26].strip()
            try:
                rn = int(rnum_s)
            except ValueError:
                continue
            triple = (ch, rn, ic)
            if triple not in seen_triples:
                seen_triples.add(triple)
                triples.append([ch, rn, ic])
            ri = triple_to_resindex.get(triple)
            if ri is None:
                ri = triple_to_resindex.get((ch, rn, ""))
            if ri is not None and ri not in seen_ri:
                seen_ri.add(ri)
                res_indices.append(ri)
    pockets_res[pocket_no] = res_indices
    pocket_residue_triples.append(triples)

# Distance from each pocket C-alpha centroid to active site C-alpha centroid
active_coords = np.asarray([resindex_to_coord[ri] for ri in act_res_indices], dtype=np.float64)
active_center = np.mean(active_coords, axis=0)
pockets_dist = {}
for pocket_no in range(pocket_count):
    rlist = pockets_res[pocket_no]
    if rlist:
        pcoords = np.asarray([resindex_to_coord[ri] for ri in rlist], dtype=np.float64)
        pcenter = np.mean(pcoords, axis=0)
        pockets_dist[pocket_no] = round(float(np.linalg.norm(pcenter - active_center)), 1)
    else:
        pockets_dist[pocket_no] = 0.0

# Run unperturbed ANM
anm = ANM("normal")
anm.buildHessian(calphas, cutoff=NMA_CUTOFF, gamma=1)
anm.calcModes(n_modes=None)
anm_used, _ = sliceModel(anm, calphas, act_selector)
n_modes_total = len(anm)
n_modes_100 = min(100, n_modes_total)
n_modes_200 = min(200, n_modes_total)

act_res_set = set(act_res_indices)
results = {}
for pocket_no in range(pocket_count):
    rlist = pockets_res[pocket_no]
    if not rlist or n_modes_total == 0:
        results[pocket_no] = [0.0, 0.0, 0.0]
        continue
    indices_to_perturb = [i for i in rlist if i not in act_res_set]
    anm_mod = ANM("modified")
    anm_mod.buildHessian(
        calphas,
        cutoff=NMA_CUTOFF,
        gamma=GammaResidue(calphas, res_nos=indices_to_perturb, frac_change=SPRING_FRAC),
    )
    anm_mod.calcModes(n_modes=None)
    anm_mod_used, _ = sliceModel(anm_mod, calphas, act_selector)
    diff_100 = float(quantify_difference(anm_used, anm_mod_used, no_modes=n_modes_100))
    diff_200 = float(quantify_difference(anm_used, anm_mod_used, no_modes=n_modes_200))
    diff_all = float(quantify_difference(anm_used, anm_mod_used, no_modes=n_modes_total))
    results[pocket_no] = [diff_100, diff_200, diff_all]

# Build exact 7 SVM features matching run_allopred.py lines 207-276
svm_features = [
    ("Number of Alpha Spheres :_r", "raw"),
    ("E_200", "ranked"),
    ("Score :_r", "raw"),
    ("E_all", "ranked"),
    ("dist_to_active_r", "raw"),
    ("pocket_size_r", "raw"),
    ("fpocket_rank_r", "raw"),
]
svm_features_range = {
    "Number of Alpha Spheres :_r": (36.0, 2276.0),
    "Score :_r": (-6.782, 70.118),
    "dist_to_active_r": (0.1, 110.6),
    "pocket_size_r": (2.0, 275.0),
    "fpocket_rank_r": (0.0, 83.0),
}

rows = []
for pocket_no in range(pocket_count):
    psize = max(len(pockets_res[pocket_no]), 1)
    rows.append({
        "fpocket_rank": pocket_no,
        "pocket_size": float(len(pockets_res[pocket_no])),
        "dist_to_active": float(pockets_dist[pocket_no]),
        "E_200": float(results[pocket_no][1]) / float(psize),
        "E_all": float(results[pocket_no][2]) / float(psize),
        "Number of Alpha Spheres :": float(pockets_info[pocket_no]["Number of Alpha Spheres :"]),
        "Score :": float(pockets_info[pocket_no]["Score :"]),
    })

pocket_feats = {p: {} for p in range(pocket_count)}
for feat_name, mode in svm_features:
    base_col = feat_name[:-2] if mode == "raw" else feat_name
    ordered = sorted(rows, key=lambda r: (-float(r[base_col]), int(r["fpocket_rank"])))
    for rank_i, row in enumerate(ordered):
        pno = int(row["fpocket_rank"])
        if mode == "ranked":
            pocket_feats[pno][feat_name] = round((rank_i + 1) / float(len(ordered)), 4)
        else:
            lo, hi = svm_features_range[feat_name]
            scaled = (float(row[base_col]) - lo) / float(hi - lo)
            pocket_feats[pno][feat_name] = round(scaled, 4)

svm_in = Path(f"{input_prefix}.svm")
svm_lines = []
for pno in range(pocket_count):
    parts = ["0 "]
    for idx, (feat_name, _) in enumerate(svm_features):
        parts.append(f" {idx + 1}:{pocket_feats[pno][feat_name]}")
    svm_lines.append("".join(parts))
svm_in.write_text("\n".join(svm_lines) + "\n", encoding="utf-8")

svm_pred = Path(f"{input_prefix}.pred")
svm_model = allopred_repo / "svm_model.txt"
proc = subprocess.run(
    [str(svm_classify_bin), str(svm_in), str(svm_model), str(svm_pred)],
    capture_output=True,
    text=True,
    check=False,
)
if proc.returncode != 0:
    raise RuntimeError(f"svm_classify failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:400]}")

pred_scores = [float(line.strip()) for line in svm_pred.read_text(encoding="utf-8").splitlines() if line.strip()]
out_json_path.write_text(
    json.dumps({
        "pocket_svm_scores": pred_scores,
        "pocket_residue_triples": pocket_residue_triples,
    }),
    encoding="utf-8",
)
"""


def map_allopred_pocket_scores(
    pocket_svm_scores: Sequence[float],
    pocket_residue_indices: Sequence[Sequence[int]],
    n_residues: int,
) -> np.ndarray:
    """Map AlloPred per-pocket SVM-light decision values to per-residue scores.

    Residues belonging to one or more pockets receive the maximum SVM decision value
    across their containing pockets (higher = more allosteric). Residues outside all
    detected pockets receive ``min(0.0, min_pocket_score - 1.0)`` so non-pocket
    residues never outrank a negatively-scored pocket while preserving exact raw
    SVM-light decision values on pocket residues.
    """
    if n_residues == 0:
        return np.zeros(0, dtype=np.float64)
    if len(pocket_svm_scores) != len(pocket_residue_indices):
        raise ValueError(
            f"pocket_svm_scores length ({len(pocket_svm_scores)}) must match "
            f"pocket_residue_indices length ({len(pocket_residue_indices)})"
        )
    if not pocket_svm_scores:
        return np.zeros(n_residues, dtype=np.float64)

    clean_pocket_scores = [
        float(val) if math.isfinite(float(val)) else 0.0 for val in pocket_svm_scores
    ]
    min_pocket = min(clean_pocket_scores)
    bg_score = 0.0 if min_pocket > 0.0 else min_pocket - 1.0
    scores = np.full(n_residues, bg_score, dtype=np.float64)
    assigned = np.zeros(n_residues, dtype=bool)

    for score_val, idx_list in zip(clean_pocket_scores, pocket_residue_indices):
        for idx in idx_list:
            if 0 <= idx < n_residues and (not assigned[idx] or score_val > scores[idx]):
                scores[idx] = score_val
                assigned[idx] = True

    return scores


class AlloPredSolver:
    """Cross-Paradigm: AlloPred FPocket + ProDy ANM perturbation + SVM-light (Greener & Sternberg 2015)."""

    def __init__(
        self,
        *,
        fpocket_bin: Path | None = None,
        svm_classify_bin: Path | None = None,
        allopred_repo: Path | None = None,
        python_bin: Path | None = None,
        timeout_sec: float = 900.0,
        canonicalize: bool = True,
    ) -> None:
        self._fpocket_bin = fpocket_bin
        self._svm_classify_bin = svm_classify_bin
        self._allopred_repo = allopred_repo
        self._python_bin = python_bin
        self._timeout_sec = float(timeout_sec)
        self._canonicalize = bool(canonicalize)
        self.metadata = SolverMetadata(
            solver_name="allopred",
            family="cross_paradigm",
            paradigm="ml_dl",
            taxonomy_group="cross_paradigm",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_ASD",
            leakage_clean_targets=get_leakage_clean_targets("allopred"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=0.003862,
            hyperparameters={
                "tool": "allopred",
                "nma_atoms": "calpha",
                "nma_cutoff_A": 15.0,
                "spring_frac": 1.5,
                "svm_support_vectors": 1520,
                "score_aggregation": "max_pocket_svm_decision",
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": {"1BTL": 0.003862, "3CHY": 0.000468},
                "checkpoint_sha256": get_model_checkpoint_sha256("allopred"),
                "r3_compatible": False,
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
        del graph, seed
        t0 = time.perf_counter()
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "AlloPredSolver requires heavy-atom coordinates for FPocket (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        if n == 0:
            raise ValueError("CleanedStructure contains zero residues.")

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        ortho_indices = resolve_orthosteric_indices(work_struct, orthosteric_keys)
        if not ortho_indices:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=[r.key for r in structure.residues],
                residue_scores=[0.0] * n,
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=time.perf_counter() - t0,
            )

        fpocket_exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")
        svm_exe = (
            self._svm_classify_bin
            if self._svm_classify_bin is not None
            else ml_tool_path("bin/svm_classify")
        )
        repo_dir = (
            self._allopred_repo
            if self._allopred_repo is not None
            else ml_tool_path("repos/allopred")
        )
        py_exe = self._python_bin if self._python_bin is not None else biophys_python_path()

        for label, path in (
            ("svm_classify", svm_exe),
            ("allopred repo", repo_dir),
            ("biophys python", py_exe),
        ):
            if not path.exists():
                raise FileNotFoundError(f"AlloPred dependency {label} not found: {path}")

        with tempfile.TemporaryDirectory(prefix="allopred_") as tmpdir:
            tmp_path = Path(tmpdir)
            prefix = structure.pdb_id.lower() or "apo"
            pdb_path = tmp_path / f"{prefix}.pdb"
            residue_map = write_cleaned_pdb(work_struct, pdb_path)

            # Build act_res.txt from cleaned PDB coordinates/chains matching ortho_indices
            idx_to_entry = {int(entry["idx"]): entry for entry in residue_map}
            act_tokens = [
                f"{idx_to_entry[idx]['resseq']}:{idx_to_entry[idx]['pdb_chain']}"
                for idx in ortho_indices
                if idx in idx_to_entry
            ]
            if not act_tokens:
                return SolverOutput(
                    target_id=structure.pdb_id,
                    residue_keys=[r.key for r in structure.residues],
                    residue_scores=[0.0] * n,
                    connectivity_matrix=None,
                    metadata=self.metadata,
                    runtime_sec=time.perf_counter() - t0,
                )
            act_res_path = tmp_path / "act_res.txt"
            act_res_path.write_text(",".join(act_tokens) + "\n", encoding="utf-8")

            # Step 1: Run fpocket
            fp_proc = subprocess.run(
                [str(fpocket_exe), "-f", str(pdb_path)],
                cwd=tmpdir,
                env=ml_cache_env(),
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if fp_proc.returncode != 0:
                raise RuntimeError(
                    f"fpocket exited with status {fp_proc.returncode} for AlloPred: "
                    f"{(fp_proc.stderr or fp_proc.stdout).strip()[:400]}"
                )

            # Step 2: Run official AlloPred NMA + SVM-light driver inside biophys Python
            driver_path = tmp_path / "_allopred_driver.py"
            driver_path.write_text(_ALLOPRED_DRIVER_SCRIPT, encoding="utf-8")
            result_json = tmp_path / "allopred_result.json"

            ap_proc = subprocess.run(
                [
                    str(py_exe),
                    str(driver_path),
                    str(repo_dir),
                    str(svm_exe),
                    prefix,
                    str(act_res_path),
                    str(result_json),
                ],
                cwd=tmpdir,
                env=ml_cache_env(),
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if ap_proc.returncode != 0:
                raise RuntimeError(
                    f"AlloPred driver exited with status {ap_proc.returncode}: "
                    f"{(ap_proc.stderr or ap_proc.stdout).strip()[:500]}"
                )

            payload = json.loads(result_json.read_text(encoding="utf-8"))
            pocket_svm_scores = payload.get("pocket_svm_scores", [])
            pocket_triples = payload.get("pocket_residue_triples", [])

            lookup = build_pdb_residue_lookup(residue_map)
            pocket_residue_indices: list[list[int]] = []
            for triples in pocket_triples:
                idxs: list[int] = []
                seen: set[int] = set()
                for ch, rn, ic in triples:
                    orig_idx = lookup.get((str(ch), int(rn), str(ic)))
                    if orig_idx is None:
                        orig_idx = lookup.get((str(ch), int(rn), ""))
                    if orig_idx is not None and orig_idx not in seen:
                        seen.add(orig_idx)
                        idxs.append(orig_idx)
                pocket_residue_indices.append(idxs)

            scores = map_allopred_pocket_scores(pocket_svm_scores, pocket_residue_indices, n)

        final_scores = np.where(np.isfinite(scores), scores, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in final_scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )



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


class DeepAlloSolver:
    """``DeepAllo`` fine-tuned ``ProtBert-BFD`` + ``fpocket`` + AutoGluon 1.1.1 solver.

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
            taxonomy_group="cross_paradigm",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="ASD_Release_201909_AS_ProtBert_AutoGluon",
            leakage_clean_targets=get_leakage_clean_targets("deepallo"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "R3_ca_compatible": False,
                "citation": "Khokhar, Keskin & Gursoy (2025), Bioinformatics 10.1093/bioinformatics/btaf294",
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
            result = run_python_worker(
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


class IFSiteSolver:
    """``IFSite`` ``ESM-IF1`` + 40-model LightGBM ensemble solver.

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
            taxonomy_group="cross_paradigm",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Inverse_Folding_ESM_IF1_BindingMOAD_LightGBM",
            leakage_clean_targets=get_leakage_clean_targets("ifsite"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "R3_ca_compatible": False,
                "encoder": "esm_if1_gvp4_t16_142M_UR50",
                "n_lgbm_models": 40,
                "aggregation": "mean_ensemble_probability",
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": float(raw_native_se3_drift),
                "checkpoint_sha256": get_model_checkpoint_sha256("ifsite"),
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
            raise ValueError("Cannot run IFSiteSolver on an empty structure.")
        max_atoms = max((len(atoms) for atoms in structure.heavy_atoms_by_idx), default=0)
        if structure.resolution_tier.value == "R3" or max_atoms <= 1:
            raise RuntimeError(
                "IFSiteSolver requires experimental backbone [N, CA, C] coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported (HF-01)."
            )

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        chains = build_backbone_coords_per_chain(work_struct)
        if any(bool(ch.get("used_virtual_nc")) for ch in chains):
            raise RuntimeError(
                "IFSiteSolver requires experimental backbone [N, CA, C] coordinates; "
                "virtual N/C reconstruction is disabled per HF-01."
            )
        payload = {
            "models_dir": str(ml_tool_path("repos/binding-sites/models")),
            "chains": [{"coords": ch["coords"]} for ch in chains],
        }
        result = run_python_worker(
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



_DEFAULT_COVIB_CACHE_DIR: Path = REPO_ROOT / "outputs" / "cache" / "covib_allatom"


# ---------------------------------------------------------------------------
# 2. COVIB Paper-Faithful (Szalai et al. 2026) — OpenMM Lanczos HVP + ZIG-ZAG + FPocket
# ---------------------------------------------------------------------------

_COVIB_WORKER_SCRIPT = r'''
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import openmm
from openmm import LangevinMiddleIntegrator, app, unit
from pdbfixer import PDBFixer
from scipy.linalg import eigh_tridiagonal

_SCORE_RE = re.compile(r"HEADER\s+0\s+-\s+Pocket\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?)")


def _write_heavy_pdb(heavy_atoms, coords_A: np.ndarray, out_p: Path) -> None:
    lines = []
    serial = 1
    for a in heavy_atoms:
        r = a.residue
        ch = (r.chain.id or "A")[:1]
        try:
            rseq = int(r.id)
        except ValueError:
            rseq = r.index + 1
        ic = (r.insertionCode or " ")[:1]
        el = a.element.symbol.upper()[:2]
        an = a.name.strip()[:4]
        af = f"{an:<4s}" if (len(an) == 4 or len(el) == 2) else f" {an:<3s}"
        x, y, z = coords_A[a.index]
        lines.append(
            f"ATOM  {serial % 100000:5d} {af} {r.name[:3]:>3s} {ch:1s}{rseq:4d}{ic:1s}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}  "
        )
        serial += 1
    lines.append("END")
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _zigzag_worker(args):
    (
        fixed_pdb_str,
        pos0_nm,
        dirs_chunk,
        conf_ids,
        work_dir_str,
        n_zig_steps,
        step_amp_nm,
        zag_max_iter,
        zag_tol_kj_mol_nm,
        n_threads,
    ) = args
    pdb = app.PDBFile(fixed_pdb_str)
    ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2 * unit.nanometer,
    )
    plat = openmm.Platform.getPlatformByName("CPU")
    integrator = LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    sim = app.Simulation(
        pdb.topology,
        system,
        integrator,
        plat,
        {"Threads": str(n_threads), "DeterministicForces": "true"},
    )
    zag_tol = float(zag_tol_kj_mol_nm) * unit.kilojoule_per_mole / unit.nanometer

    heavy_atoms = [
        a for a in pdb.topology.atoms() if a.element is not None and a.element.symbol != "H"
    ]
    out_paths = []
    work_dir = Path(work_dir_str)
    for c_idx, d_nm in zip(conf_ids, dirs_chunk):
        cur = pos0_nm.copy()
        for _ in range(n_zig_steps):
            cur = cur + step_amp_nm * d_nm
            sim.context.setPositions(cur * unit.nanometer)
            sim.minimizeEnergy(tolerance=zag_tol, maxIterations=zag_max_iter)
            cur = (
                sim.context.getState(getPositions=True)
                .getPositions(asNumpy=True)
                .value_in_unit(unit.nanometer)
                .astype(np.float64)
            )
        cpath = work_dir / f"conf_{c_idx:03d}.pdb"
        _write_heavy_pdb(heavy_atoms, cur * 10.0, cpath)
        out_paths.append(str(cpath))
    return out_paths


def main() -> None:
    pdb_in = Path(sys.argv[1])
    fpocket_bin = sys.argv[2]
    n_conf = int(sys.argv[3])
    n_lanczos_modes = int(sys.argv[4])
    n_modes = int(sys.argv[5])
    n_zig_steps = int(sys.argv[6])
    zag_max_iter = int(sys.argv[7])
    seed = int(sys.argv[8])
    work_dir = Path(sys.argv[9])
    res_map_json = Path(sys.argv[10])
    out_json = Path(sys.argv[11])

    residue_map = json.loads(res_map_json.read_text(encoding="utf-8"))
    n_res = len(residue_map)
    lookup = {
        (str(e["pdb_chain"]), int(e["resseq"]), str(e["icode"])): int(e["idx"])
        for e in residue_map
    }

    def _run_and_parse_fpocket(pdb_path_str: str) -> np.ndarray:
        pdb_path = Path(pdb_path_str)
        subprocess.run(
            [fpocket_bin, "-f", pdb_path.name],
            cwd=str(pdb_path.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        pockets_dir = pdb_path.parent / f"{pdb_path.stem}_out" / "pockets"
        p_scores = np.zeros(n_res, dtype=np.float64)
        if not pockets_dir.exists():
            return p_scores
        for pf in sorted(pockets_dir.glob("pocket*_atm.pdb")):
            txt = pf.read_text(encoding="utf-8", errors="ignore")
            sm = _SCORE_RE.search(txt)
            val = float(sm.group(1)) if sm else 0.0
            if not math.isfinite(val) or val < 0.0:
                val = 0.0
            seen = set()
            for line in txt.splitlines():
                if not line.startswith("ATOM  ") or len(line) < 27:
                    continue
                ch = line[21].strip()
                try:
                    rseq = int(line[22:26].strip())
                except ValueError:
                    continue
                ic = line[26].strip()
                idx = lookup.get((ch, rseq, ic))
                if idx is None:
                    idx = lookup.get((ch, rseq, ""))
                if idx is not None:
                    seen.add(idx)
            for idx in seen:
                if val > p_scores[idx]:
                    p_scores[idx] = val
        return p_scores

    # 1. Static apo reference pure geometric FPocket Pocket Score (HEADER 0, zero ML)
    score_apo = _run_and_parse_fpocket(str(pdb_in))

    # 2. Sanitize modified residue atom names (e.g. MSE->MET SE->SD, drop phosphate atoms)
    san_pdb = work_dir / "sanitized.pdb"
    san_lines = []
    for line in pdb_in.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  "):
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            if rname == "MET" and aname == "SE":
                line = line[:12] + " SD " + line[16:76] + " S  "
            elif aname in ("P", "O1P", "O2P", "O3P", "OP1", "OP2", "OP3"):
                continue
        san_lines.append(line)
    san_pdb.write_text("\n".join(san_lines) + "\n", encoding="utf-8")

    # 3. Build AMBER amber14-all + OBC2 Generalized Born system via PDBFixer + OpenMM
    fixer = PDBFixer(filename=str(san_pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)

    fixed_pdb = work_dir / "fixed.pdb"
    with fixed_pdb.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)

    ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        fixer.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2 * unit.nanometer,
    )
    n_atoms = system.getNumParticles()
    masses = np.array(
        [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_atoms)],
        dtype=np.float64,
    )
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(np.maximum(masses, 1.0)), 3)
    sqrt_m = np.sqrt(np.maximum(masses, 1.0))

    n_cpus = os.cpu_count() or 4
    plat = openmm.Platform.getPlatformByName("CPU")
    integrator = LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    sim = app.Simulation(
        fixer.topology,
        system,
        integrator,
        plat,
        {"Threads": str(min(12, n_cpus)), "DeterministicForces": "true"},
    )
    sim.context.setPositions(fixer.positions)
    sim.minimizeEnergy(
        tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=300
    )
    pos0 = (
        sim.context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
        .astype(np.float64)
    )
    pos0_flat = pos0.ravel()

    # 4. Matrix-free Lanczos all-atom mass-weighted Hessian via central finite-difference HVP
    com = np.sum(pos0 * masses[:, None], axis=0) / max(float(np.sum(masses)), 1e-12)
    rel = pos0 - com
    rb = np.zeros((3 * n_atoms, 6), dtype=np.float64)
    for k in range(3):
        rb[k::3, k] = sqrt_m
    rb[:, 3] = (
        np.column_stack([np.zeros(n_atoms), -rel[:, 2], rel[:, 1]]) * sqrt_m[:, None]
    ).ravel()
    rb[:, 4] = (
        np.column_stack([rel[:, 2], np.zeros(n_atoms), -rel[:, 0]]) * sqrt_m[:, None]
    ).ravel()
    rb[:, 5] = (
        np.column_stack([-rel[:, 1], rel[:, 0], np.zeros(n_atoms)]) * sqrt_m[:, None]
    ).ravel()
    Q_rb, _ = np.linalg.qr(rb)

    eps0 = 5e-4  # nm * sqrt(Da)

    def _hvp(z: np.ndarray) -> np.ndarray:
        z = z - Q_rb @ (Q_rb.T @ z)
        zn = float(np.linalg.norm(z))
        if zn < 1e-14:
            return np.zeros_like(z)
        eps_eff = eps0 / zn
        dz = eps_eff * (inv_sqrt_m * z)
        sim.context.setPositions((pos0_flat + dz).reshape(n_atoms, 3))
        f_plus = (
            sim.context.getState(getForces=True)
            .getForces(asNumpy=True)
            .value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            .ravel()
        )
        sim.context.setPositions((pos0_flat - dz).reshape(n_atoms, 3))
        f_minus = (
            sim.context.getState(getForces=True)
            .getForces(asNumpy=True)
            .value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            .ravel()
        )
        hv = inv_sqrt_m * ((f_minus - f_plus) / (2.0 * eps_eff))
        return hv - Q_rb @ (Q_rb.T @ hv)

    dim = 3 * n_atoms
    m_target = min(n_lanczos_modes, max(1, dim - 6))
    k_lanczos = min(max(2 * m_target, 40), dim - 6)
    V = np.zeros((dim, k_lanczos), dtype=np.float64)
    alphas = np.zeros(k_lanczos, dtype=np.float64)
    betas = np.zeros(max(k_lanczos - 1, 1), dtype=np.float64)

    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim)
    v -= Q_rb @ (Q_rb.T @ v)
    v_norm = float(np.linalg.norm(v))
    v = v / max(v_norm, 1e-12)

    k_actual = k_lanczos
    for j in range(k_lanczos):
        V[:, j] = v
        w = _hvp(v)
        alphas[j] = float(np.dot(v, w))
        if j == k_lanczos - 1:
            break
        # Full two-pass CGS reorthogonalization
        w -= V[:, : j + 1] @ (V[:, : j + 1].T @ w)
        w -= V[:, : j + 1] @ (V[:, : j + 1].T @ w)
        w -= Q_rb @ (Q_rb.T @ w)
        b = float(np.linalg.norm(w))
        betas[j] = b
        if b < 1e-12:
            k_actual = j + 1
            break
        v = w / b

    if k_actual >= 2:
        _, evecs_T = eigh_tridiagonal(alphas[:k_actual], betas[: k_actual - 1])
    else:
        evecs_T = np.ones((1, 1), dtype=np.float64)

    m_keep = min(m_target, k_actual)
    modes_mw = V[:, :k_actual] @ evecs_T[:, :m_keep]
    modes_cart = (modes_mw * inv_sqrt_m[:, None]).T.reshape(m_keep, n_atoms, 3)

    # 5. Select top n_modes most collective all-atom modes by collectivity index kappa_m
    kappas = np.zeros(m_keep, dtype=np.float64)
    for m in range(m_keep):
        flat = modes_cart[m].ravel()
        nz = np.flatnonzero(np.abs(flat) > 1e-10)
        if nz.size > 0 and flat[int(nz[0])] < 0.0:
            modes_cart[m] *= -1.0
        d2 = np.sum(modes_cart[m] ** 2, axis=1)
        p = d2 / max(float(np.sum(d2)), 1e-30)
        p_nz = p[p > 1e-30]
        kappas[m] = float(np.exp(-np.sum(p_nz * np.log(p_nz))) / max(n_atoms, 1))

    n_sel = min(n_modes, m_keep)
    top_idx = np.argsort(kappas)[::-1][:n_sel]
    sel_modes = modes_cart[top_idx]

    heavy_idx = np.array(
        [a.index for a in fixer.topology.atoms() if a.element is not None and a.element.symbol != "H"],
        dtype=np.int64,
    )
    for m in range(sel_modes.shape[0]):
        rms = float(np.sqrt(np.mean(np.sum(sel_modes[m, heavy_idx] ** 2, axis=1))))
        if rms > 1e-12:
            sel_modes[m] /= rms

    # 6. Random trixer (-1, 0, +1) & mixer (U[-1, 1]) +/- pairs
    n_pairs = max(1, n_conf // 2)
    n_trixer = n_pairs // 2
    n_mixer = n_pairs - n_trixer
    directions = []
    for _ in range(n_trixer):
        c = rng.choice([-1.0, 0.0, 1.0], size=sel_modes.shape[0])
        if np.all(c == 0.0):
            c[0] = 1.0
        d = np.tensordot(c, sel_modes, axes=(0, 0))
        d /= max(float(np.sqrt(np.mean(np.sum(d[heavy_idx] ** 2, axis=1)))), 1e-12)
        directions.append(d)
        directions.append(-d)
    for _ in range(n_mixer):
        c = rng.uniform(-1.0, 1.0, size=sel_modes.shape[0])
        d = np.tensordot(c, sel_modes, axes=(0, 0))
        d /= max(float(np.sqrt(np.mean(np.sum(d[heavy_idx] ** 2, axis=1)))), 1e-12)
        directions.append(d)
        directions.append(-d)
    directions = directions[:n_conf]

    # 7. TRUE iterative ZIG-ZAG curvilinear flexing (parallelized across CPU cores)
    zag_tol_kj_mol_nm = 41.84  # 1.0 kcal/(mol*A)
    step_amp_nm = 0.08  # 0.8 A per zig step (2.4 A total for 3 steps)

    if len(directions) <= 8:
        conf_paths = _zigzag_worker(
            (
                str(fixed_pdb),
                pos0,
                directions,
                list(range(len(directions))),
                str(work_dir),
                n_zig_steps,
                step_amp_nm,
                zag_max_iter,
                zag_tol_kj_mol_nm,
                min(4, n_cpus),
            )
        )
    else:
        n_workers = min(8, n_cpus, len(directions))
        threads_per_worker = max(1, min(2, n_cpus // n_workers))
        chunks = []
        for w_i in range(n_workers):
            c_ids = list(range(w_i, len(directions), n_workers))
            if not c_ids:
                continue
            d_chunk = [directions[idx] for idx in c_ids]
            chunks.append(
                (
                    str(fixed_pdb),
                    pos0,
                    d_chunk,
                    c_ids,
                    str(work_dir),
                    n_zig_steps,
                    step_amp_nm,
                    zag_max_iter,
                    zag_tol_kj_mol_nm,
                    threads_per_worker,
                )
            )
        conf_paths = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res_paths in ex.map(_zigzag_worker, chunks):
                conf_paths.extend(res_paths)
        conf_paths.sort()

    # 8. Parallel pure-geometric MIT FPocket Pocket Score (HEADER 0) across conformers
    max_fp_workers = min(12, n_cpus)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_fp_workers) as ex:
        conf_scores = list(ex.map(_run_and_parse_fpocket, conf_paths))

    score_mat = (
        np.vstack(conf_scores) if conf_scores else np.zeros((1, n_res), dtype=np.float64)
    )
    gain = np.maximum(0.0, score_mat - score_apo[None, :])
    open_freq = np.mean(score_mat > (score_apo[None, :] + 0.05), axis=0)
    mean_gain = np.mean(gain, axis=0)
    scores = 0.4 * open_freq + 0.6 * mean_gain

    out_json.write_text(
        json.dumps(
            {
                "scores": [float(v) for v in scores],
                "score_apo": [float(v) for v in score_apo],
                "mean_gain": [float(v) for v in mean_gain],
                "open_freq": [float(v) for v in open_freq],
                "n_conformers": len(conf_paths),
                "n_atoms": n_atoms,
                "n_lanczos_modes": m_keep,
                "top_kappa_max": float(np.max(kappas[top_idx])) if top_idx.size else 0.0,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
'''


def _run_covib_r3_ca_anm_fallback(
    structure: CleanedStructure,
    *,
    n_conformers: int = 60,
    n_modes: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Automatic Cα ANM collective normal-mode random mixer flexing fallback for Tier R3.

    Zero side-chain reconstruction: flexes Cα coordinates along low-frequency
    collective ANM modes and measures transient local Cα cavity dilation
    (positive decrease in local 10 Å neighbor packing + increase in mean k-NN
    distance relative to the static apo Cα structure).
    """
    n = len(structure.residues)
    if n < 4:
        return np.zeros(n, dtype=np.float64)

    canon = canonicalize_se3_structure(structure)
    keys = [r.key for r in canon.residues]
    order, inv_order = canonical_permutation(keys)
    ca = np.asarray(canon.ca_coords[order], dtype=np.float64)

    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    mask = (dist2 > 1e-6) & (dist2 <= 15.0**2)
    H = np.zeros((3 * n, 3 * n), dtype=np.float64)
    ii, jj = np.where(mask)
    for i, j in zip(ii, jj):
        if j <= i:
            continue
        v = diff[i, j]
        block = -np.outer(v, v) / dist2[i, j]
        H[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = block
        H[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = block
        H[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] -= block
        H[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] -= block

    hi = min(6 + n_modes - 1, 3 * n - 1)
    if hi < 6:
        return np.zeros(n, dtype=np.float64)

    evals, evecs = eigh(H, subset_by_index=[6, hi])
    for m_i in range(evecs.shape[1]):
        col = evecs[:, m_i]
        nz = np.flatnonzero(np.abs(col) > 1e-8)
        if nz.size > 0 and col[int(nz[0])] < 0.0:
            evecs[:, m_i] = -col
    modes = evecs.T.reshape(-1, n, 3)
    weights = 1.0 / np.sqrt(np.maximum(evals, 1e-6))
    weights /= max(float(np.linalg.norm(weights)), 1e-12)

    d_apo = np.sqrt(np.maximum(dist2, 0.0))
    # Smooth Cα packing density (10 Å sigmoid) avoids discontinuous step jumps under 1e-15 FP noise
    off_diag = ~np.eye(n, dtype=bool)
    nbrs_apo = np.sum(np.where(off_diag, 1.0 / (1.0 + np.exp(np.clip((d_apo - 10.0) / 0.5, -40.0, 40.0))), 0.0), axis=1)
    k_nn = min(6, n - 1)
    knn_apo = np.mean(np.sort(d_apo, axis=1)[:, 1 : k_nn + 1], axis=1)

    rng = np.random.default_rng(seed)
    dilation_acc = np.zeros(n, dtype=np.float64)
    for _ in range(n_conformers):
        coeffs = rng.normal(size=modes.shape[0]) * weights
        disp = np.tensordot(coeffs, modes, axes=(0, 0))
        rms = float(np.sqrt(np.mean(np.sum(disp**2, axis=1))))
        amp = float(rng.uniform(1.5, 3.0))
        if rms > 1e-8:
            disp = disp * (amp / rms)
        ca_c = ca + disp
        diff_c = ca_c[:, None, :] - ca_c[None, :, :]
        d_c = np.sqrt(np.maximum(np.sum(diff_c * diff_c, axis=-1), 0.0))
        nbrs_c = np.sum(np.where(off_diag, 1.0 / (1.0 + np.exp(np.clip((d_c - 10.0) / 0.5, -40.0, 40.0))), 0.0), axis=1)
        knn_c = np.mean(np.sort(d_c, axis=1)[:, 1 : k_nn + 1], axis=1)
        packing_drop = np.maximum(0.0, (nbrs_apo - nbrs_c) / np.maximum(nbrs_apo, 1.0))
        knn_open = np.maximum(0.0, (knn_c - knn_apo) / np.maximum(knn_apo, 1.0))
        dilation_acc += 0.5 * packing_drop + 0.5 * knn_open

    scores_canon = dilation_acc / float(n_conformers)
    return scores_canon[inv_order]


class COVIBPaperFaithfulSolver:
    """Quarantined post-mortem open-source all-atom COVIB pipeline (Szalai et al. 2026).

    Computes ``M=150`` lowest non-trivial all-atom mass-weighted normal modes via
    matrix-free Lanczos central finite-difference Hessian-vector products in
    OpenMM (``amber14-all`` + ``implicit/obc2`` GB), selects the top 20 most
    collective modes by collectivity index ``kappa_m``, generates 100 conformers
    (25 trixer + 25 mixer +/- pairs) via iterative ZIG-ZAG curvilinear flexing
    (alternating displacement + OpenMM local minimization to gradient norm
    < 1 kcal/mol/A), and scores differential cryptic pocket opening with
    ``FPocket Pocket Score`` (``HEADER 0``, Le Guilloux 2009 supervised PLS).
    Quarantined out of the pure-classical registry (see ``NR-005``).
    """

    def __init__(
        self,
        *,
        n_conformers: int = 100,
        n_lanczos_modes: int = 150,
        n_modes: int = 20,
        n_zig_steps: int = 3,
        min_iterations: int = 20,
        cache_dir: Path | None = _DEFAULT_COVIB_CACHE_DIR,
        python_bin: Path | None = None,
        fpocket_bin: Path | None = None,
        timeout_sec: float = 900.0,
    ) -> None:
        self._n_conformers = int(n_conformers)
        self._n_lanczos_modes = int(n_lanczos_modes)
        self._n_modes = int(n_modes)
        self._n_zig_steps = int(n_zig_steps)
        self._min_iterations = int(min_iterations)
        self._cache_dir = cache_dir
        self._python_bin = python_bin
        self._fpocket_bin = fpocket_bin
        self._timeout_sec = float(timeout_sec)
        self.metadata = SolverMetadata(
            solver_name="covib_allatom_zigzag_fpocket",
            family="percolation_modes",
            paradigm="hybrid_prior",
            taxonomy_group="cross_paradigm",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            r3_policy="unsupported",
            uses_se3_canonicalization=True,
            hyperparameters={
                "status": "quarantined_deprecated_cf01_cf02",
                "quarantine_reason": "Unconverged OpenMM Lanczos (CF-02) + FPocket HEADER 0 supervised PLS (CF-01); quarantined out of pure-classical registry (see NR-005).",
                "pipeline_provenance": "OpenMM_amber14all_OBC2_GB_Lanczos_HVP + ZIG_ZAG + FPocket_MIT_PocketScore",
                "force_field": "AMBER_amber14all_OBC2_GB",
                "uses_force_field": True,
                "emits_connectivity_matrix": False,
                "fpocket_score_field": "HEADER 0 - Pocket Score (Le Guilloux 2009 supervised PLS)",
                "n_lanczos_modes": self._n_lanczos_modes,
                "n_collective_modes": self._n_modes,
                "n_conformers": self._n_conformers,
                "superposition": "25_trixer_plus_25_mixer_plus_minus_pairs",
                "n_zig_steps": self._n_zig_steps,
                "zig_step_A": 0.8,
                "zag_grad_tol_kcal_mol_A": 1.0,
                "zag_max_iterations": self._min_iterations,
                "r3_fallback": "disabled_quarantined",
            },
            version="0.3.0",
        )

    def _cache_path(self, structure: CleanedStructure, seed: int) -> Path | None:
        if self._cache_dir is None:
            return None
        coord_hash = structure_coord_hash(structure)
        pdb_tag = (structure.pdb_id or "apo").lower()
        return (
            self._cache_dir
            / f"{pdb_tag}_{coord_hash}_s{seed}_m{self._n_lanczos_modes}_c{self._n_conformers}.json"
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del graph, orthosteric_keys
        t0 = time.perf_counter()
        n = len(structure.residues)
        keys = [r.key for r in structure.residues]

        if structure.resolution_tier == ResolutionTier.R3:
            scores = _run_covib_r3_ca_anm_fallback(
                structure,
                n_conformers=self._n_conformers,
                n_modes=self._n_modes,
                seed=seed,
            )
            scores = np.where(np.isfinite(scores), scores, 0.0)
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[float(v) for v in scores],
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=time.perf_counter() - t0,
            )

        # Check deterministic SE(3)+permutation-invariant cache
        cpath = self._cache_path(structure, seed)
        if cpath is not None and cpath.exists():
            try:
                cached = json.loads(cpath.read_text(encoding="utf-8"))
                score_by_key = dict(zip(cached["residue_keys"], cached["scores"]))
                if len(score_by_key) == n and all(k in score_by_key for k in keys):
                    scores = np.asarray([float(score_by_key[k]) for k in keys], dtype=np.float64)
                    return SolverOutput(
                        target_id=structure.pdb_id,
                        residue_keys=keys,
                        residue_scores=[float(v) for v in scores],
                        connectivity_matrix=None,
                        metadata=self.metadata,
                        runtime_sec=time.perf_counter() - t0,
                    )
            except (OSError, KeyError, ValueError, TypeError):
                pass

        py_exe = self._python_bin if self._python_bin is not None else biophys_python_path()
        fp_exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")

        canon = canonicalize_se3_structure(structure)
        with tempfile.TemporaryDirectory(prefix="covib_") as tmpdir:
            tmp = Path(tmpdir)
            worker_script = tmp / "covib_worker.py"
            worker_script.write_text(_COVIB_WORKER_SCRIPT, encoding="utf-8")
            pdb_path = tmp / "apo.pdb"
            res_map_path = tmp / "res_map.json"
            out_json = tmp / "covib_out.json"
            residue_map = write_cleaned_pdb(canon, pdb_path)
            res_map_path.write_text(json.dumps(residue_map), encoding="utf-8")

            proc = subprocess.run(
                [
                    str(py_exe),
                    str(worker_script),
                    str(pdb_path),
                    str(fp_exe),
                    str(self._n_conformers),
                    str(self._n_lanczos_modes),
                    str(self._n_modes),
                    str(self._n_zig_steps),
                    str(self._min_iterations),
                    str(seed),
                    str(tmp),
                    str(res_map_path),
                    str(out_json),
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"COVIB worker failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[:500]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            scores = np.asarray(payload["scores"], dtype=np.float64)

        scores = np.where(np.isfinite(scores), scores, 0.0)
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(
                json.dumps(
                    {
                        "pdb_id": structure.pdb_id,
                        "seed": seed,
                        "n_lanczos_modes": self._n_lanczos_modes,
                        "n_conformers": self._n_conformers,
                        "residue_keys": keys,
                        "scores": [float(v) for v in scores],
                    }
                ),
                encoding="utf-8",
            )

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


# Backwards-compatible alias while downstream registry migrates to COVIBPaperFaithfulSolver
COVIBOpenSolver = COVIBPaperFaithfulSolver



__all__ = [
    "_DEFAULT_COVIB_CACHE_DIR",
    "AlloPredSolver",
    "COVIBOpenSolver",
    "COVIBPaperFaithfulSolver",
    "DeepAlloSolver",
    "IFSiteSolver",
    "_run_covib_r3_ca_anm_fallback",
    "build_backbone_coords_per_chain",
    "deterministic_fpocket_volume",
    "map_allopred_pocket_scores",
    "parse_fpocket_19_features",
    "parse_fpocket_pocket_residues",
    "project_pocket_scores_to_residues",
]
