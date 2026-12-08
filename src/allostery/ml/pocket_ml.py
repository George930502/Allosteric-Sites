"""M1 Pocket-ML Allosteric Site Discovery Solvers.

Implements three Track B-ML (``track="B"``, ``paradigm="ml_dl"``) pocket-level machine learning
baselines with lazy ``.tools/`` resolution so this module imports cleanly in
offline CI:

- ``FPocketDrugScoreSolver`` (``fpocket_drug_score``, Schmidtke & Barril 2010):
  FPocket 4.x built-in 5-descriptor logistic regression druggability score
  (``HEADER 1 - Drug Score``).
- ``P2RankSolver`` (``p2rank``, Krivak & Hoksza 2018):
  P2Rank 2.5.1 default zero-MSA Random Forest ligandability predictor
  (per-residue ``probability`` from ``*_residues.csv``).
- ``AlloPredSolver`` (``allopred``, Greener & Sternberg 2015):
  Official FPocket + ProDy ANM perturbation + SVM-light classifier
  (``svm_model.txt``, 1520 support vectors; requires orthosteric seed).
"""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery.interface import SolverMetadata, SolverOutput
from allostery.ml._shared import (
    biophys_python_path,
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_cache_env,
    ml_tool_path,
    resolve_orthosteric_indices,
    resolve_tool,
    write_cleaned_pdb,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

_FPOCKET_DRUG_RE = re.compile(r"HEADER\s+1\s+-\s+Drug\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?)")
_RNUM_ICODE_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")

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


def parse_fpocket_drug_scores(
    out_dir: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> tuple[np.ndarray, int]:
    """Parse FPocket ``*_out/pockets/pocket*_atm.pdb`` ``HEADER 1 - Drug Score`` to per-residue max in ``[0, 1]``."""
    drug_scores = np.zeros(n_residues, dtype=np.float64)
    pockets_dir = out_dir / "pockets"
    if not pockets_dir.exists():
        return drug_scores, 0

    lookup = build_pdb_residue_lookup(residue_map)
    pocket_files = sorted(pockets_dir.glob("pocket*_atm.pdb"))
    n_pockets = 0

    for pfile in pocket_files:
        text = pfile.read_text(encoding="utf-8", errors="ignore")
        match = _FPOCKET_DRUG_RE.search(text)
        drug_val = float(match.group(1)) if match else 0.0
        if not math.isfinite(drug_val):
            drug_val = 0.0
        drug_val = min(1.0, max(0.0, drug_val))
        n_pockets += 1

        seen_indices: set[int] = set()
        for line in text.splitlines():
            if not line.startswith("ATOM  ") or len(line) < 27:
                continue
            chain = line[21].strip()
            resseq_str = line[22:26].strip()
            icode = line[26].strip()
            try:
                resseq = int(resseq_str)
            except ValueError:
                continue
            orig_idx = lookup.get((chain, resseq, icode))
            if orig_idx is None:
                orig_idx = lookup.get((chain, resseq, ""))
            if orig_idx is not None:
                seen_indices.add(orig_idx)

        for idx in seen_indices:
            if drug_val > drug_scores[idx]:
                drug_scores[idx] = drug_val

    return drug_scores, n_pockets


def parse_p2rank_residues_csv(
    csv_path: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Parse P2Rank ``*_residues.csv`` ``probability`` column into per-residue scores in ``[0, 1]``."""
    scores = np.zeros(n_residues, dtype=np.float64)
    if not csv_path.exists():
        raise FileNotFoundError(f"P2Rank residues CSV not found: {csv_path}")

    lookup = build_pdb_residue_lookup(residue_map)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"P2Rank residues CSV has no header: {csv_path}")
        norm_fields = [f.strip() for f in reader.fieldnames]
        if "probability" not in norm_fields:
            raise ValueError(
                f"P2Rank residues CSV missing 'probability' column (found {norm_fields})"
            )

        for raw_row in reader:
            row = {k.strip(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k is not None}
            chain = row.get("chain", "")
            label = row.get("residue_label", "")
            prob_str = row.get("probability", "")
            m = _RNUM_ICODE_RE.match(label)
            if m is None:
                continue
            resseq = int(m.group(1))
            icode = m.group(2)
            try:
                prob = float(prob_str)
            except ValueError:
                continue
            if not math.isfinite(prob):
                continue
            prob = min(1.0, max(0.0, prob))
            orig_idx = lookup.get((chain, resseq, icode))
            if orig_idx is None:
                orig_idx = lookup.get((chain, resseq, ""))
            if orig_idx is not None and prob > scores[orig_idx]:
                scores[orig_idx] = prob

    return scores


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


def _resolve_p2rank_java_home(java_home: Path | None = None) -> Path:
    """Resolve the OpenJDK ``JAVA_HOME`` directory for P2Rank."""
    if java_home is not None:
        return java_home
    jvm_cand = ml_tool_path("envs/ml_java/lib/jvm")
    if (jvm_cand / "bin" / "java").exists():
        return jvm_cand
    env_cand = ml_tool_path("envs/ml_java")
    if (env_cand / "bin" / "java").exists():
        return env_cand
    return jvm_cand


class FPocketDrugScoreSolver:
    """M1 Core: FPocket 4.x learned druggability logistic regression (Schmidtke & Barril 2010)."""

    def __init__(
        self,
        *,
        fpocket_bin: Path | None = None,
        timeout_sec: float = 120.0,
        canonicalize: bool = True,
    ) -> None:
        self._fpocket_bin = fpocket_bin
        self._timeout_sec = float(timeout_sec)
        self._canonicalize = bool(canonicalize)
        self.metadata = SolverMetadata(
            solver_name="fpocket_drug_score",
            family="pocket_ml",
            paradigm="ml_dl",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Hybrid_Geometric_RF",
            leakage_clean_targets=get_leakage_clean_targets("fpocket_drug_score"),
            hyperparameters={
                "tool": "fpocket",
                "score_field": "HEADER 1 - Drug Score (Schmidtke & Barril 2010 logistic druggability)",
                "score_aggregation": "max_druggability_score",
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": {"1BTL": 0.1294, "3CHY": 0.0236},
                "checkpoint_sha256": get_model_checkpoint_sha256("fpocket_drug_score"),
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
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "FPocketDrugScoreSolver requires heavy-atom coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")

        with tempfile.TemporaryDirectory(prefix="fpocket_drug_") as tmpdir:
            pdb_path = Path(tmpdir) / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            residue_map = write_cleaned_pdb(work_struct, pdb_path)
            proc = subprocess.run(
                [str(exe), "-f", str(pdb_path)],
                cwd=tmpdir,
                env=ml_cache_env(),
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"fpocket exited with status {proc.returncode} on {pdb_path.name}: "
                    f"{(proc.stderr or proc.stdout).strip()[:400]}"
                )
            out_dir = Path(tmpdir) / f"{pdb_path.stem}_out"
            drug_scores, _ = parse_fpocket_drug_scores(out_dir, residue_map, n)

        final_scores = np.where(np.isfinite(drug_scores), drug_scores, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in final_scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


class P2RankSolver:
    """M1 Core: P2Rank 2.5.1 default zero-MSA Random Forest ligandability predictor (Krivak & Hoksza 2018)."""

    def __init__(
        self,
        *,
        prank_bin: Path | None = None,
        java_home: Path | None = None,
        timeout_sec: float = 180.0,
        canonicalize: bool = True,
    ) -> None:
        self._prank_bin = prank_bin
        self._java_home = java_home
        self._timeout_sec = float(timeout_sec)
        self._canonicalize = bool(canonicalize)
        self.metadata = SolverMetadata(
            solver_name="p2rank",
            family="pocket_ml",
            paradigm="ml_dl",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_PDBbind_Coach",
            leakage_clean_targets=get_leakage_clean_targets("p2rank"),
            hyperparameters={
                "tool": "p2rank_2.5.1",
                "model": "default_zero_msa",
                "score_column": "probability",
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": {"1BTL": 0.4106, "3CHY": 0.2405},
                "checkpoint_sha256": get_model_checkpoint_sha256("p2rank"),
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
        del graph, orthosteric_keys
        t0 = time.perf_counter()
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "P2RankSolver requires heavy-atom coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        prank_exe = (
            self._prank_bin
            if self._prank_bin is not None
            else ml_tool_path("p2rank/p2rank_2.5.1/prank")
        )
        if not prank_exe.exists():
            raise FileNotFoundError(f"P2Rank executable not found: {prank_exe}")

        jh = _resolve_p2rank_java_home(self._java_home)
        base_env = ml_cache_env()
        base_env["JAVA_HOME"] = str(jh)
        base_env["PATH"] = f"{jh / 'bin'}:{base_env.get('PATH', '')}"

        with tempfile.TemporaryDirectory(prefix="p2rank_") as tmpdir:
            tmp_path = Path(tmpdir)
            pdb_path = tmp_path / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            out_dir = tmp_path / "p2rank_out"
            residue_map = write_cleaned_pdb(work_struct, pdb_path)

            proc = subprocess.run(
                [
                    str(prank_exe),
                    "predict",
                    "-f",
                    str(pdb_path),
                    "-o",
                    str(out_dir),
                    "-seed",
                    str(int(seed)),
                    "-threads",
                    "1",
                    "-visualizations",
                    "0",
                ],
                cwd=tmpdir,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"P2Rank exited with status {proc.returncode} on {pdb_path.name}: "
                    f"{(proc.stderr or proc.stdout).strip()[:400]}"
                )
            res_csv = out_dir / f"{pdb_path.name}_residues.csv"
            scores = parse_p2rank_residues_csv(res_csv, residue_map, n)

        final_scores = np.where(np.isfinite(scores), scores, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in final_scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


class AlloPredSolver:
    """M1 Secondary: AlloPred FPocket + ProDy ANM perturbation + SVM-light (Greener & Sternberg 2015)."""

    def __init__(
        self,
        *,
        fpocket_bin: Path | None = None,
        svm_classify_bin: Path | None = None,
        allopred_repo: Path | None = None,
        python_bin: Path | None = None,
        timeout_sec: float = 300.0,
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
            family="pocket_ml",
            paradigm="ml_dl",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_ASD",
            leakage_clean_targets=get_leakage_clean_targets("allopred"),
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


__all__ = [
    "AlloPredSolver",
    "FPocketDrugScoreSolver",
    "P2RankSolver",
    "map_allopred_pocket_scores",
    "parse_fpocket_drug_scores",
    "parse_p2rank_residues_csv",
]
