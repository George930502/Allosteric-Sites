"""Learned Hybrid Allosteric & Binding-Site Discovery Solvers.

Implements five active learned-hybrid baselines under ``evalpipe 0.6.0``
(``paradigm="hybrid_prior"``, ``taxonomy_group="hybrid"``) spanning subtypes
``H-CM``, ``H-CD``, ``H-MD``, and ``H-CMD``:

1. :class:`AlloPredSolver` (``allopred``, ``H-CM``; Greener & Sternberg 2015):
   FPocket + ProDy ANM perturbation + SVM-light classifier (requires orthosteric seed).
2. :class:`DeepPocketSolver` (``deeppocket``, ``H-CD``; Aggarwal et al. 2021):
   FPocket 4.2.3 barycenters + ``molgrid 0.5.5`` 0.5 A 3D CNN pocket ranker + 3D U-Net
   pocket segmenter (Zenodo ``10.5281/zenodo.13833813`` checkpoints); runs natively on
   Linux when ``envs/deeppocket/bin/python`` is provisioned (Docker fallback only if absent).
3. :class:`MEFAlloSiteSolver` (``mef_allosite``, ``H-CMD``; Ugurlu et al. 2024):
   FPocket 4.0.2 (with deterministic alpha-sphere volume) + Biopython/PyBioMed/MathFeature +
   12 official AutoGluon 0.6.2 ``WeightedEnsemble_L2`` models (11/12 carry nonzero
   ``NeuralNetFastAI``/``NeuralNetTorch`` weight, mean 0.2933); runs natively on Linux
   when ``envs/mef_allosite/bin/python`` is provisioned (Docker fallback only if absent).
4. :class:`DeepAlloSolver` (``deepallo``, ``H-CMD``; Khokhar et al. 2025,
   *Bioinformatics* ``10.1093/bioinformatics/btaf294``):
   FPocket 19 geometric descriptors + MTL-finetuned ``ProtBert-BFD`` + AutoGluon 1.1.1
   ``WeightedEnsemble_L3`` trained on ``ASD_Release_201909``.
5. :class:`IFSiteSolver` (``ifsite``, ``H-MD``; Carbery et al. 2024,
   *J. Cheminform.* ``10.1186/s13321-024-00821-4``):
   ``ESM-IF1`` structural encoder + 40-model LightGBM ensemble.

Every external subprocess runs strictly inside ``tempfile.TemporaryDirectory()`` with
``cwd=tmpdir`` so zero scratch files leak.
"""

from __future__ import annotations

import inspect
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

from allostery._ml_runtime import (
    extract_canonical_chain_sequences,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_cache_env,
    ml_env_python,
    ml_tool_path,
    resolve_openbabel_datadir,
    resolve_repo_path,
    run_python_worker,
)
from allostery._shared import (
    PRODY_EIGH_SHIM,
    biophys_python_path,
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    is_ca_only_structure,
    parse_fpocket_pocket_atom_residues,
    resolve_orthosteric_indices,
    resolve_remote_config,
    resolve_solver_timeout_sec,
    run_docker_worker,
    run_fpocket,
    tools_root,
    write_cleaned_pdb,
)
from allostery.interface import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle

# Self-contained Python 3 driver executed inside .tools/envs/biophys/bin/python
# to run exact official AlloPred ProDy NMA perturbation + feature extraction + svm_classify.
_ALLOPRED_DRIVER_SCRIPT = (
    r"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Pin BLAS/OpenMP to single thread per process before importing NumPy/SciPy so
# worker processes never oversubscribe CPU threads during parallel ANM eigh().
for _thr_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thr_var] = "1"

import numpy as np
"""
    + PRODY_EIGH_SHIM
    + r"""
SPRING_FRAC = 1.5
NMA_CUTOFF = 15
_WORKER_STATE = {}


def _init_pocket_worker(
    allopred_repo_str,
    pdb_file,
    act_selector,
    ref_npz_path,
    n_modes_100,
    n_modes_200,
    n_modes_total,
):
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_var] = "1"
    if allopred_repo_str not in sys.path:
        sys.path.insert(0, allopred_repo_str)

    from prody import ANM, confProDy, parsePDB, sliceModel
    from functions.nma_methods import GammaResidue, quantify_difference

    confProDy(verbosity="none")
    pro = parsePDB(pdb_file)
    calphas = pro.select("calpha")
    with np.load(ref_npz_path) as ref_data:
        anm_ref = ANM("normal_sliced")
        anm_ref.setEigens(ref_data["eigvecs"], ref_data["eigvals"])

    _WORKER_STATE["calphas"] = calphas
    _WORKER_STATE["act_selector"] = act_selector
    _WORKER_STATE["anm_used"] = anm_ref
    _WORKER_STATE["n_modes_100"] = int(n_modes_100)
    _WORKER_STATE["n_modes_200"] = int(n_modes_200)
    _WORKER_STATE["n_modes_total"] = int(n_modes_total)
    _WORKER_STATE["ANM"] = ANM
    _WORKER_STATE["sliceModel"] = sliceModel
    _WORKER_STATE["GammaResidue"] = GammaResidue
    _WORKER_STATE["quantify_difference"] = quantify_difference


def _eval_single_pocket(task):
    pocket_no, indices_to_perturb = task
    calphas = _WORKER_STATE["calphas"]
    act_selector = _WORKER_STATE["act_selector"]
    anm_used = _WORKER_STATE["anm_used"]
    n_modes_100 = _WORKER_STATE["n_modes_100"]
    n_modes_200 = _WORKER_STATE["n_modes_200"]
    n_modes_total = _WORKER_STATE["n_modes_total"]
    ANM = _WORKER_STATE["ANM"]
    sliceModel = _WORKER_STATE["sliceModel"]
    GammaResidue = _WORKER_STATE["GammaResidue"]
    quantify_difference = _WORKER_STATE["quantify_difference"]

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
    return pocket_no, [diff_100, diff_200, diff_all]


def main():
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
    pending_tasks = []
    for pocket_no in range(pocket_count):
        rlist = pockets_res[pocket_no]
        if not rlist or n_modes_total == 0:
            results[pocket_no] = [0.0, 0.0, 0.0]
            continue
        indices_to_perturb = [i for i in rlist if i not in act_res_set]
        pending_tasks.append((pocket_no, indices_to_perturb))

    default_workers = min(8, os.cpu_count() or 1)
    try:
        n_workers = max(1, int(os.environ.get("ALLOPRED_WORKERS", str(default_workers))))
    except ValueError:
        n_workers = max(1, default_workers)
    effective_workers = min(n_workers, len(pending_tasks)) if pending_tasks else 1

    if effective_workers <= 1:
        for pocket_no, indices_to_perturb in pending_tasks:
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
    else:
        ref_npz_path = str(Path(f"{input_prefix}_anm_ref.npz").resolve())
        np.savez(
            ref_npz_path,
            eigvecs=anm_used.getEigvecs(),
            eigvals=anm_used.getEigvals(),
        )
        # Release parent's full unperturbed ANM before spawning workers to reduce peak RSS.
        del anm
        with ProcessPoolExecutor(
            max_workers=effective_workers,
            initializer=_init_pocket_worker,
            initargs=(
                str(allopred_repo),
                str(Path(pdb_file).resolve()),
                act_selector,
                ref_npz_path,
                n_modes_100,
                n_modes_200,
                n_modes_total,
            ),
        ) as executor:
            for pocket_no, diffs in executor.map(_eval_single_pocket, pending_tasks):
                results[pocket_no] = diffs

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


if __name__ == "__main__":
    main()
"""
)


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

    clean_pocket_scores = [float(val) if math.isfinite(float(val)) else 0.0 for val in pocket_svm_scores]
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
    """Hybrid H-CM: AlloPred FPocket + ProDy ANM perturbation + SVM-light (Greener & Sternberg 2015)."""

    def __init__(
        self,
        *,
        fpocket_bin: Path | None = None,
        svm_classify_bin: Path | None = None,
        allopred_repo: Path | None = None,
        python_bin: Path | None = None,
        timeout_sec: float | None = None,
        canonicalize_se3: bool = True,
    ) -> None:
        self._fpocket_bin = fpocket_bin
        self._svm_classify_bin = svm_classify_bin
        self._allopred_repo = allopred_repo
        self._python_bin = python_bin
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self._canonicalize = bool(canonicalize_se3)
        self.metadata = SolverMetadata(
            solver_name="allopred",
            family="physics_ml_hybrid",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CM",
            hardware_tier="classical_cpu_gpu",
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
                "raw_native_se3_drift_by_ref": {"1BTL": 0.003862, "3CHY": 0.000468},
                "checkpoint_sha256": get_model_checkpoint_sha256("allopred"),
                "r3_compatible": False,
            },
            version="0.3.0",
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
        if is_ca_only_structure(structure):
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

        svm_exe = self._svm_classify_bin if self._svm_classify_bin is not None else ml_tool_path("bin/svm_classify")
        repo_dir = self._allopred_repo if self._allopred_repo is not None else ml_tool_path("repos/allopred")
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
            residue_map = write_cleaned_pdb(
                work_struct,
                pdb_path,
                sequential_resseq=True,
                preserve_order=not self._canonicalize,
            )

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
            effective_timeout = resolve_solver_timeout_sec(self._timeout_sec)
            run_fpocket(
                pdb_path,
                fpocket_bin=self._fpocket_bin,
                env=ml_cache_env(),
                timeout_sec=effective_timeout,
            )

            # Step 2: Run official AlloPred NMA + SVM-light driver inside biophys Python
            driver_path = tmp_path / "_allopred_driver.py"
            driver_path.write_text(_ALLOPRED_DRIVER_SCRIPT, encoding="utf-8")
            result_json = tmp_path / "allopred_result.json"
            driver_env_extra: dict[str, str] = {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
            }
            if "ALLOPRED_WORKERS" in os.environ:
                driver_env_extra["ALLOPRED_WORKERS"] = os.environ["ALLOPRED_WORKERS"]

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
                env=ml_cache_env(driver_env_extra),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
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
    return parse_fpocket_pocket_atom_residues(
        pocket_pdb_text,
        residue_lookup,
        default_chain="A",
    )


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


def build_backbone_coords_per_chain(
    structure: CleanedStructure,
) -> list[dict[str, Any]]:
    """Build exact ``(L, 3, 3)`` ``[N, CA, C]`` backbone arrays per chain for ESM-IF1.

    Uses the exact experimental coordinates from ``structure.heavy_atoms_by_idx``
    identically to ``esm.inverse_folding.util.extract_coords_from_structure()``.
    Any isolated missing terminal ``N`` or ``C`` atom is preserved as ``np.nan``
    so ESM-IF1's GVP encoder natively masks only those incomplete residues.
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

        n_missing_nc = 0
        n_complete_backbone = 0
        for pos in range(length):
            need_n = not bool(np.all(np.isfinite(coords[pos, 0, :])))
            need_c = not bool(np.all(np.isfinite(coords[pos, 2, :])))
            if need_n or need_c:
                n_missing_nc += 1
            else:
                n_complete_backbone += 1

        chains_out.append(
            {
                "chain": chain_id,
                "orig_indices": orig_indices,
                "coords": coords.astype(np.float32).tolist(),
                "n_missing_nc": n_missing_nc,
                "n_complete_backbone": n_complete_backbone,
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

_IFSITE_WORKER_SCRIPT = r"""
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
"""


# ---------------------------------------------------------------------------
# Solver implementations
# ---------------------------------------------------------------------------


class DeepAlloSolver:
    """``DeepAllo`` fine-tuned ``ProtBert-BFD`` + ``fpocket`` + AutoGluon 1.1.1 solver.

    Runs ``fpocket`` on the canonicalized (or raw, when ``canonicalize_se3=False``) cleaned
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
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 0.011627,
    ) -> None:
        self._canonicalize = bool(canonicalize_se3)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="deepallo",
            family="learned_hybrid",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CMD",
            hardware_tier="classical_cpu_gpu",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="ASD_Release_201909_ProtBert_BFD_AutoGluon",
            leakage_clean_targets=get_leakage_clean_targets("deepallo"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "R3_ca_compatible": False,
                "hybrid_composition": "3-way H-CMD: Classical(FPocket) + ML(AutoGluon) + DL(ProtBERT-BFD)",
                "citation": "Khokhar, Keskin & Gursoy (2025), Bioinformatics 41(6):btaf294, DOI: 10.1093/bioinformatics/btaf294",
                "training_corpus": (
                    "ASD_Release_201909 (2,029 PDBs / 350 UniProts shipped in official "
                    "DeepAllo/source_data/ASD_Release_201909_AS.txt)"
                ),
                "training_source_discrepancy_note": (
                    "Upstream Bioinformatics 2025 manuscript cites ASD2023 (207 proteins), "
                    "whereas the official GitHub repository scripts and shipped data train on "
                    "ASD_Release_201909; leakage_clean_targets is audited against the official "
                    "ASD_Release_201909_AS.txt release."
                ),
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
            version="0.3.0",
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

        if is_ca_only_structure(structure):
            raise RuntimeError(
                "DeepAlloSolver requires all-atom heavy-atom geometry for fpocket; "
                "incompatible with R3 Cα-only structures."
            )

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure

        pockets_payload: list[dict[str, Any]] = []
        pocket_res_lists: list[list[int]] = []
        with tempfile.TemporaryDirectory(prefix="deepallo_fpocket_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "target.pdb"
            residue_map = write_cleaned_pdb(
                work_struct,
                pdb_path,
                preserve_order=not self._canonicalize,
            )
            residue_lookup = build_pdb_residue_lookup(residue_map)

            out_dir = run_fpocket(pdb_path, env=ml_cache_env(), timeout_sec=self._timeout_sec)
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
                                    feats_19[6] = deterministic_fpocket_volume(pqr_file.read_text(encoding="utf-8"))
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
                "mtl_weights_path": str(ml_tool_path("models/deepallo/mtl/prot-bert-deepallo-mtl.bin")),
                "automl_dir": str(ml_tool_path("models/deepallo/automl")),
                "chains": chains,
                "pockets": pockets_payload,
            }
            result = run_python_worker(
                ml_env_python("ml_deepallo"),
                _DEEPALLO_WORKER_SCRIPT,
                payload,
                timeout=self._timeout_sec,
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
    coordinates to guarantee ``<= 1e-6`` SE(3)+permutation invariance. Requires
    backbone N/CA/C coordinates (``r3_policy="unsupported"``; Tier R3 Cα-only
    structures are rejected cleanly).
    """

    def __init__(
        self,
        *,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 0.116378,
    ) -> None:
        self._canonicalize = bool(canonicalize_se3)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="ifsite",
            family="learned_hybrid",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-MD",
            hardware_tier="classical_cpu_gpu",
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
                "citation": "Carbery et al. (2024), J. Cheminform. 16:32, DOI: 10.1186/s13321-024-00821-4",
                "encoder": "esm_if1_gvp4_t16_142M_UR50",
                "n_lgbm_models": 40,
                "aggregation": "mean_ensemble_probability",
                "multi_chain_continuous_adaptation": (
                    "Wrapper adaptation: scores all chains in the biological "
                    "assembly and emits continuous 40-model mean probability (acc/40.0) for "
                    "evalpipe PR-AUC/AUROC rather than upstream single-chain chains[:1] unanimous "
                    "40/40 binary intersection + PyMOL 1.5 A point-cloud DBSCAN."
                ),
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": float(raw_native_se3_drift),
                "checkpoint_sha256": get_model_checkpoint_sha256("ifsite"),
            },
            version="0.3.0",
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
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "IFSiteSolver requires experimental backbone [N, CA, C] coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        chains = build_backbone_coords_per_chain(work_struct)
        if sum(int(ch.get("n_complete_backbone", 0)) for ch in chains) == 0:
            raise RuntimeError(
                "IFSiteSolver requires experimental backbone [N, CA, C] coordinates; "
                "found zero complete backbone residues."
            )
        payload = {
            "models_dir": str(resolve_repo_path("binding-sites") / "models"),
            "chains": [{"coords": ch["coords"]} for ch in chains],
        }
        result = run_python_worker(
            ml_env_python("ml_torch"),
            _IFSITE_WORKER_SCRIPT,
            payload,
            timeout=self._timeout_sec,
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


# ---------------------------------------------------------------------------
# 4. DeepPocketSolver (H-CD: FPocket + 3D CNN Ranker + 3D U-Net Segmenter)
# ---------------------------------------------------------------------------

_DEEPPOCKET_WORKER_SCRIPT = r"""
import json
import os
import subprocess
import sys
from pathlib import Path

import molgrid
import numpy as np
import prody
import torch
import torch.nn.functional as F

repo_dir = Path(sys.argv[1])
class_ckpt_path = Path(sys.argv[2])
seg_ckpt_path = Path(sys.argv[3])
pdb_path = Path(sys.argv[4])
seg_top_k = int(sys.argv[5])
seg_threshold = float(sys.argv[6])
mask_dist = float(sys.argv[7])
out_json = Path(sys.argv[8])

sys.path.insert(0, str(repo_dir))
from get_centers import get_centers  # noqa: E402
from model import Model  # noqa: E402
from segment_pockets import Output_Coordinates, predicted_AA, preprocess_output  # noqa: E402
from types_and_gninatyper import create_types, gninatype  # noqa: E402
from unet import Unet  # noqa: E402

prody.confProDy(verbosity="none")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
molgrid.set_gpu_enabled(use_cuda)

work_dir = pdb_path.parent
os.chdir(str(work_dir))

fp_proc = subprocess.run(
    ["fpocket", "-f", pdb_path.name],
    cwd=str(work_dir),
    capture_output=True,
    text=True,
    check=False,
)
fpocket_dir = work_dir / f"{pdb_path.stem}_out" / "pockets"
pocket_pdbs = sorted(fpocket_dir.glob("pocket*_atm.pdb")) if fpocket_dir.exists() else []
if fp_proc.returncode != 0 or not pocket_pdbs:
    out_json.write_text(json.dumps({"n_pockets": 0, "pockets": []}), encoding="utf-8")
    sys.exit(0)

# Compute deterministic pocket barycenters sorted strictly by pocket integer ID
get_centers(str(fpocket_dir))
bary_path = fpocket_dir / "bary_centers.txt"
bary_rows = []
for raw_line in bary_path.read_text(encoding="utf-8").splitlines():
    parts = raw_line.strip().split()
    if len(parts) >= 4:
        bary_rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
bary_rows.sort(key=lambda r: r[0])
if not bary_rows:
    out_json.write_text(json.dumps({"n_pockets": 0, "pockets": []}), encoding="utf-8")
    sys.exit(0)

bary_path.write_text(
    "\n".join(f"{pid}\t{x}\t{y}\t{z}" for pid, x, y, z in bary_rows) + "\n",
    encoding="utf-8",
)

protein_gninatype = gninatype(str(pdb_path))
class_types = create_types(str(bary_path), protein_gninatype)
types_lines = [ln for ln in Path(class_types).read_text(encoding="utf-8").splitlines() if ln.strip()]
n_pockets = len(types_lines)

# Stage 1: Official DeepPocket 3D CNN Classifier (Model + softmax[:, 1])
class_model = Model().to(device)
class_ckpt = torch.load(str(class_ckpt_path), map_location=device)
class_state = class_ckpt["model_state_dict"] if "model_state_dict" in class_ckpt else class_ckpt
class_model.load_state_dict(class_state)
class_model.eval()

batch_size = min(n_pockets, 50)
ep_cls = molgrid.ExampleProvider(
    shuffle=False,
    stratify_receptor=False,
    labelpos=0,
    balanced=False,
    iteration_scheme=molgrid.IterationScheme.LargeEpoch,
    default_batch_size=batch_size,
)
ep_cls.populate(class_types)
gmaker_cls = molgrid.GridMaker()
dims_cls = gmaker_cls.grid_dimensions(ep_cls.num_types())

probs_list = []
with torch.no_grad():
    input_tensor = torch.zeros((batch_size,) + dims_cls, dtype=torch.float32, device=device)
    float_labels = torch.zeros((batch_size, 4), dtype=torch.float32, device=device)
    for batch in ep_cls:
        batch.extract_labels(float_labels)
        centers = float_labels[:, 1:]
        for b in range(batch_size):
            center = molgrid.float3(float(centers[b][0]), float(centers[b][1]), float(centers[b][2]))
            gmaker_cls.forward(center, batch[b].coord_sets[0], input_tensor[b])
        logits = class_model(input_tensor[:, :14])
        probs_batch = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        probs_list.extend(float(v) for v in probs_batch)

probs = probs_list[:n_pockets]
ranked_items = sorted(
    zip(probs, [r[0] for r in bary_rows], types_lines),
    key=lambda item: (-item[0], item[1]),
)

# Stage 2: Official DeepPocket 3D U-Net Segmenter on top seg_top_k ranked pockets
seg_types_path = Path(class_types).with_name(Path(class_types).stem + "_ranked.types")
seg_types_path.write_text("\n".join(item[2] for item in ranked_items) + "\n", encoding="utf-8")

seg_model = Unet(1, None)
seg_ckpt = torch.load(str(seg_ckpt_path), map_location=device)
raw_seg_state = seg_ckpt["model_state_dict"] if "model_state_dict" in seg_ckpt else seg_ckpt
clean_seg_state = {
    (k[len("module."):] if k.startswith("module.") else k): v
    for k, v in raw_seg_state.items()
}
seg_model.load_state_dict(clean_seg_state)
seg_model.to(device)
seg_model.eval()

prot_prody = prody.parsePDB(str(pdb_path))
ca_chids = prot_prody.getChids()
ca_resnums = prot_prody.getResnums()
atom_resindices = prot_prody.getResindices()
resindex_to_cr = {}
for idx_a in range(len(atom_resindices)):
    ri = int(atom_resindices[idx_a])
    if ri not in resindex_to_cr:
        resindex_to_cr[ri] = (str(ca_chids[idx_a]).strip(), int(ca_resnums[idx_a]))

ep_seg = molgrid.ExampleProvider(
    shuffle=False,
    stratify_receptor=False,
    iteration_scheme=molgrid.IterationScheme.LargeEpoch,
    default_batch_size=1,
)
ep_seg.populate(str(seg_types_path))
gmaker_seg = molgrid.GridMaker(dimension=32.0)
dims_seg = gmaker_seg.grid_dimensions(ep_seg.num_types())

segmented_map = {}
if seg_top_k > 0:
    with torch.no_grad():
        seg_input = torch.zeros((1,) + dims_seg, dtype=torch.float32, device=device)
        seg_labels = torch.zeros((1, 4), dtype=torch.float32, device=device)
        for rank_idx, batch in enumerate(ep_seg):
            if rank_idx >= min(seg_top_k, len(ranked_items)):
                break
            pid = ranked_items[rank_idx][1]
            batch.extract_labels(seg_labels)
            c0 = seg_labels[0, 1:]
            center = molgrid.float3(float(c0[0]), float(c0[1]), float(c0[2]))
            gmaker_seg.forward(center, batch[0].coord_sets[0], seg_input[0])
            mask_pred = seg_model(seg_input[:, :14]).detach().cpu()
            mask_bin = preprocess_output(mask_pred[0], seg_threshold)
            pred_coords = Output_Coordinates(mask_bin, center)
            if pred_coords is not None and len(pred_coords) > 0:
                pred_aa = predicted_AA(pred_coords, prot_prody, mask_dist)
                seg_res = sorted({resindex_to_cr[int(ri)] for ri in pred_aa if int(ri) in resindex_to_cr})
                segmented_map[pid] = [[ch, rs] for ch, rs in seg_res]
            else:
                segmented_map[pid] = []


def _parse_fpocket_res(pid: int) -> list[list[object]]:
    pfile = fpocket_dir / f"pocket{pid}_atm.pdb"
    if not pfile.exists():
        return []
    seen = set()
    for line in pfile.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM  ") or len(line) < 27:
            continue
        ch = line[21].strip()
        try:
            rs = int(line[22:26].strip())
        except ValueError:
            continue
        seen.add((ch, rs))
    return [[ch, rs] for ch, rs in sorted(seen)]


pockets_out = []
for rank_pos, (prob, pid, _tline) in enumerate(ranked_items, start=1):
    pockets_out.append(
        {
            "rank": rank_pos,
            "pocket_id": int(pid),
            "probability": float(prob),
            "segmented_residues": segmented_map.get(int(pid), []),
            "fpocket_residues": _parse_fpocket_res(int(pid)),
        }
    )

out_json.write_text(
    json.dumps({"n_pockets": len(pockets_out), "pockets": pockets_out}),
    encoding="utf-8",
)
"""


def parse_deeppocket_payload(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Convert DeepPocket CNN+U-Net JSON output into finite per-residue scores.

    For each candidate pocket, assigns its 3D CNN probability to its U-Net segmented
    residues (when non-empty), falling back to its FPocket lining residues otherwise,
    taking the maximum score per residue across all pockets.
    """
    scores = np.zeros(n_residues, dtype=np.float64)
    pockets = payload.get("pockets") or []
    if not pockets:
        return scores

    lookup = build_pdb_residue_lookup(residue_map)
    for item in pockets:
        prob = float(item.get("probability", 0.0))
        if not math.isfinite(prob) or prob <= 0.0:
            continue
        res_list = item.get("segmented_residues") or item.get("fpocket_residues") or []
        for entry in res_list:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            ch = str(entry[0]).strip()
            try:
                rs = int(entry[1])
            except (TypeError, ValueError):
                continue
            orig_idx = lookup.get((ch, rs, ""))
            if orig_idx is not None and prob > scores[orig_idx]:
                scores[orig_idx] = prob

    return np.where(np.isfinite(scores), scores, 0.0)


def _resolve_native_env_python(
    env_name: str,
    env_var: str,
    explicit_python: Path | None,
    remote_root: Path,
) -> Path:
    """Resolve native Linux Python interpreter under ``<root>/envs/<env_name>/bin/python``."""
    if explicit_python is not None:
        return Path(explicit_python)
    raw_override = os.environ.get(env_var, "").strip()
    if raw_override:
        return Path(raw_override).expanduser()
    cand_remote = ml_env_python(env_name, root=remote_root)
    if cand_remote.exists():
        return cand_remote
    cand_local = ml_env_python(env_name, root=tools_root())
    if cand_local.exists():
        return cand_local
    return cand_remote


def _resolve_provisioned_repo(
    repo_name: str,
    explicit_dir: Path | None,
    remote_root: Path,
) -> Path:
    """Resolve upstream repo under ``repos/<name>`` or ``tools/<name>`` across remote/local roots."""
    if explicit_dir is not None:
        return Path(explicit_dir)
    cand_remote = resolve_repo_path(repo_name, root=remote_root)
    if cand_remote.exists():
        return cand_remote
    cand_local = resolve_repo_path(repo_name, root=tools_root())
    if cand_local.exists():
        return cand_local
    return cand_remote


class DeepPocketSolver:
    """Official ``devalab/DeepPocket`` Hybrid ``H-CD`` solver (Aggarwal et al., *JCIM* 2021)."""

    def __init__(
        self,
        *,
        docker_image: str | None = None,
        native_python: Path | None = None,
        repo_dir: Path | None = None,
        checkpoints_dir: Path | None = None,
        seg_top_k: int = 5,
        seg_threshold: float = 0.5,
        mask_dist: float = 3.5,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 0.073980,
    ) -> None:
        self._docker_image = docker_image or os.environ.get("DEEPPOCKET_DOCKER_IMAGE", "allostery/deeppocket:py310")
        remote_root = resolve_remote_config().root
        self._remote_root = remote_root
        self._native_python = _resolve_native_env_python("deeppocket", "DEEPPOCKET_PYTHON", native_python, remote_root)
        self._repo_dir = _resolve_provisioned_repo("DeepPocket", repo_dir, remote_root)
        if checkpoints_dir is not None:
            self._checkpoints_dir = Path(checkpoints_dir)
        else:
            ckpt_candidates = (
                remote_root / "checkpoints" / "deeppocket",
                remote_root / "models" / "deeppocket",
                tools_root() / "checkpoints" / "deeppocket",
                tools_root() / "models" / "deeppocket",
            )
            self._checkpoints_dir = next(
                (p for p in ckpt_candidates if p.exists()),
                remote_root / "checkpoints" / "deeppocket",
            )
        self._seg_top_k = int(seg_top_k)
        self._seg_threshold = float(seg_threshold)
        self._mask_dist = float(mask_dist)
        self._canonicalize = bool(canonicalize_se3)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        execution_backend = "native_linux" if self._native_python.exists() else "docker_fallback"
        self.metadata = SolverMetadata(
            solver_name="deeppocket",
            family="geometry_dl_hybrid",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CD",
            hardware_tier="classical_cpu_gpu",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="scPDB_v2017_DeepPocket_CNN_UNet",
            leakage_clean_targets=get_leakage_clean_targets("deeppocket"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "tool": ("devalab/DeepPocket (FPocket 4.2.3 + molgrid 0.5.5 3D CNN ranker + 3D U-Net segmenter)"),
                "fpocket_version": "4.2.3",
                "fpocket_version_note": (
                    "Uses conda-forge fpocket 4.2.3 (upstream Discngine/fpocket stops at 4.2.4; "
                    "2021 manuscript used FPocket 3.0)."
                ),
                "molgrid_version": "0.5.5",
                "citation": "Aggarwal et al. (2021), J. Chem. Inf. Model. 62(21):5069-5079, DOI: 10.1021/acs.jcim.1c00799",
                "checkpoint_source": "Zenodo 10.5281/zenodo.13833813 (official unmodified fold-1 CNN + seg0 U-Net)",
                "seg_top_k": self._seg_top_k,
                "seg_threshold": self._seg_threshold,
                "mask_dist_A": self._mask_dist,
                "execution_backend": execution_backend,
                "docker_image": self._docker_image,
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift_ref": ("1YH2 (seed=42; 0.073980 raw SE(3)+perm vs 0.00e+00 canonicalized)"),
                "checkpoint_sha256": get_model_checkpoint_sha256("deeppocket"),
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        if n == 0:
            raise ValueError("DeepPocketSolver requires a non-empty CleanedStructure.")
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "DeepPocketSolver requires all-atom heavy coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        class_ckpt = self._checkpoints_dir / "first_model_fold1_best_test_auc_85001.pth.tar"
        seg_ckpt = self._checkpoints_dir / "seg0_best_test_IOU_91.pth.tar"
        if not self._repo_dir.exists() or not class_ckpt.exists() or not seg_ckpt.exists():
            raise FileNotFoundError(
                f"DeepPocket repo/checkpoints not found ({self._repo_dir}, {self._checkpoints_dir}). "
                f"Provision DeepPocket under ALLOSTERY_TOOLS_DIR / ALLOSTERY_REMOTE_ROOT "
                f"with native env '{self._native_python}' (or Docker fallback '{self._docker_image}')."
            )

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure

        with tempfile.TemporaryDirectory(prefix="deeppocket_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "target.pdb"
            worker_py = tmp / "run_deeppocket.py"
            out_json = tmp / "deeppocket_out.json"
            residue_map = write_cleaned_pdb(
                work_struct,
                pdb_path,
                sequential_resseq=True,
                preserve_order=not self._canonicalize,
            )
            worker_py.write_text(_DEEPPOCKET_WORKER_SCRIPT, encoding="utf-8")

            if self._native_python.exists():
                env_bin = str(self._native_python.parent)
                orig_path = os.environ.get("PATH", "")
                extra_env: dict[str, str] = {
                    "PATH": f"{env_bin}:{orig_path}" if orig_path else env_bin,
                    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                    "WANDB_MODE": "disabled",
                }
                ob_dir = resolve_openbabel_datadir(self._native_python.parent.parent)
                if ob_dir is not None:
                    extra_env["BABEL_DATADIR"] = str(ob_dir)
                effective_timeout = resolve_solver_timeout_sec(self._timeout_sec)
                proc = subprocess.run(
                    [
                        str(self._native_python),
                        str(worker_py),
                        str(self._repo_dir),
                        str(class_ckpt),
                        str(seg_ckpt),
                        str(pdb_path),
                        str(self._seg_top_k),
                        str(self._seg_threshold),
                        str(self._mask_dist),
                        str(out_json),
                    ],
                    cwd=tmpdir,
                    env=ml_cache_env(extra_env, root=self._remote_root),
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    start_new_session=True,
                    check=False,
                )
                if proc.returncode != 0 or not out_json.exists():
                    raise RuntimeError(
                        f"DeepPocket native worker failed (exit {proc.returncode}) on {structure.pdb_id}: "
                        f"{(proc.stderr or proc.stdout).strip()[-800:]}"
                    )
            else:
                proc = run_docker_worker(
                    solver_slug="deeppocket",
                    docker_image=self._docker_image,
                    work_dir=tmp,
                    mounts=[
                        (self._repo_dir, "/opt/deeppocket", "ro"),
                        (self._checkpoints_dir, "/opt/checkpoints", "ro"),
                    ],
                    container_args=[
                        "python",
                        "/work/run_deeppocket.py",
                        "/opt/deeppocket",
                        "/opt/checkpoints/first_model_fold1_best_test_auc_85001.pth.tar",
                        "/opt/checkpoints/seg0_best_test_IOU_91.pth.tar",
                        "/work/target.pdb",
                        str(self._seg_top_k),
                        str(self._seg_threshold),
                        str(self._mask_dist),
                        "/work/deeppocket_out.json",
                    ],
                    timeout_sec=self._timeout_sec,
                )
                if proc.returncode != 0 or not out_json.exists():
                    raise RuntimeError(
                        f"DeepPocket Docker worker failed (exit {proc.returncode}) on {structure.pdb_id}: "
                        f"{(proc.stderr or proc.stdout).strip()[-800:]}"
                    )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores = parse_deeppocket_payload(payload, residue_map, n)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 5. MEFAlloSiteSolver (H-CMD 3-way: FPocket + SeqDesc + 12 AutoGluon 0.6.2)
# ---------------------------------------------------------------------------

_MEF_ALLOSITE_WORKER_SCRIPT = (
    r"""from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

mef_repo = Path(sys.argv[1])
mathfeature_repo = Path(sys.argv[2])
pdb_path = Path(sys.argv[3])
use_det_vol = sys.argv[4] == "1"
out_json = Path(sys.argv[5])

kgap_script = mathfeature_repo / "methods" / "Kgap.py"
if not kgap_script.exists():
    raise FileNotFoundError(
        "Bonidia/MathFeature Kgap.py not found at %s; refusing silent skip." % (kgap_script,)
    )

sys.path.insert(0, str(mef_repo))
from autogluon.tabular import TabularPredictor  # noqa: E402
from uti import prepare_biopython, prepare_pybiomed  # noqa: E402
from uti.extract_fpocket_feature import extract_pocket_number, parse_pocket_values  # noqa: E402

work_dir = pdb_path.parent
os.chdir(str(work_dir))

# Step 1: Run fpocket 4.0.2
fp_proc = subprocess.run(
    ["fpocket", "-f", pdb_path.name],
    cwd=str(work_dir),
    capture_output=True,
    text=True,
    check=False,
)
out_dir = work_dir / f"{pdb_path.stem}_out"
pockets_dir = out_dir / "pockets"
info_path = out_dir / f"{pdb_path.stem}_info.txt"
pocket_pdbs = sorted(pockets_dir.glob("pocket*_atm.pdb")) if pockets_dir.exists() else []
if fp_proc.returncode != 0 or not pocket_pdbs or not info_path.exists():
    out_json.write_text(
        json.dumps(
            {
                "n_pockets": 0,
                "pockets": [],
                "diagnostics": {
                    "mathfeature_present": True,
                    "kgap_returncode": None,
                    "n_merged_cols": 0,
                    "n_unique_selected_features": 36,
                    "n_selected_features_from_kgap": 0,
                    "n_nan_feature_cells_per_subset": {},
                    "n_models_loaded": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    sys.exit(0)
"""
    + "\n"
    + inspect.getsource(deterministic_fpocket_volume)
    + r"""

def _det_volume_from_pqr(pqr_path: Path) -> float:
    return deterministic_fpocket_volume(pqr_path.read_text(encoding="utf-8", errors="ignore"))


# Step 2: Parse FPocket 19 features and replace MC Volume with deterministic alpha-sphere volume
raw_fp = parse_pocket_values(str(info_path))
prot_id = "TARGET"
fixed_root = work_dir / "fix_pockets"
fixed_dir = fixed_root / f"{prot_id}_fixed"
fixed_dir.mkdir(parents=True, exist_ok=True)

fp_rows = []
pocket_residues_map = {}
pocket_nums = []
for pfile in pocket_pdbs:
    pnum = extract_pocket_number(str(pfile))
    if pnum is None:
        continue
    pocket_nums.append(int(pnum))
    shutil.copy2(str(pfile), str(fixed_dir / f"pocket{pnum}_atm_fixed.pdb"))

    seen_res = set()
    for line in pfile.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM  ") or len(line) < 27:
            continue
        ch = line[21].strip()
        try:
            rs = int(line[22:26].strip())
        except ValueError:
            continue
        seen_res.add((ch, rs))
    pocket_residues_map[int(pnum)] = [[ch, rs] for ch, rs in sorted(seen_res)]

    vals = dict(raw_fp.get(str(pnum), {}))
    row = {"protein_pocket": f"{prot_id}_{pnum}"}
    for k, v in vals.items():
        try:
            row[k] = float(v)
        except (TypeError, ValueError):
            row[k] = np.nan
    if use_det_vol:
        pqr_path = pockets_dir / f"pocket{pnum}_vert.pqr"
        if pqr_path.exists():
            row["Volume"] = _det_volume_from_pqr(pqr_path)
    fp_rows.append(row)

pocket_nums = sorted(set(pocket_nums))
fpocket_df = pd.DataFrame(fp_rows)

# Step 3: Official MEF-AlloSite Biopython + PyBioMed descriptors
biopython_df = prepare_biopython.biopython_descriptor(
    protein_list=[prot_id],
    fixed_pocket_path=str(fixed_root),
).reset_index()
qso_df = prepare_pybiomed.get_pybiomed_features_QSOSW_QSOgrant(
    fixed_pocket_path=str(fixed_root),
    protein_list=[prot_id],
).reset_index()
cdt_df = prepare_pybiomed.get_cdt(
    fixed_pocket_path=str(fixed_root),
    protein_list=[prot_id],
).reset_index()
aa_df = prepare_pybiomed.get_aacomposition(
    fixed_pocket_path=str(fixed_root),
    protein_list=[prot_id],
).reset_index()
ct_df = prepare_pybiomed.get_conjointtriad(
    fixed_pocket_path=str(fixed_root),
    protein_list=[prot_id],
).reset_index()

os.chdir(str(work_dir))

# Fail-fast Bonidia/MathFeature K-gap descriptors (full 9,461-column parity; check=True)
math_df = None
kgap_returncode = None
fasta_path = work_dir / "pockets.fasta"
fasta_lines = []
for pnum in pocket_nums:
    pfile = fixed_dir / f"pocket{pnum}_atm_fixed.pdb"
    seq = prepare_biopython.sequnce_from_PDBParser(str(pfile))
    if len(seq) > 1:
        fasta_lines.append(f">{prot_id}_{pnum}\n{seq}\n")
if fasta_lines:
    fasta_path.write_text("".join(fasta_lines), encoding="utf-8")
    mf_csv = work_dir / "math_feature.csv"
    kgap_proc = subprocess.run(
        [
            sys.executable,
            str(kgap_script),
            "-i",
            str(fasta_path),
            "-l",
            "protein",
            "-k",
            "1",
            "-bef",
            "1",
            "-aft",
            "1",
            "-seq",
            "3",
            "-o",
            str(mf_csv),
        ],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    kgap_returncode = int(kgap_proc.returncode)
    if not mf_csv.exists() or mf_csv.stat().st_size == 0:
        raise RuntimeError(f"MathFeature Kgap.py produced empty or missing CSV: {mf_csv}")
    mf_raw = pd.read_csv(str(mf_csv))
    if "nameseq" not in mf_raw.columns:
        raise RuntimeError("MathFeature Kgap.py output CSV is missing 'nameseq' column.")
    mf_raw = mf_raw.rename(columns={"nameseq": "protein_pocket"})
    if "label" in mf_raw.columns:
        mf_raw = mf_raw.drop(columns=["label"])
    math_df = mf_raw

merged_df = fpocket_df
for df_part in (biopython_df, qso_df, cdt_df, aa_df, ct_df, math_df):
    if df_part is not None and "protein_pocket" in df_part.columns:
        merged_df = pd.merge(merged_df, df_part, on="protein_pocket", how="left")

# Sort rows deterministically by pocket_id
merged_df["_pnum"] = merged_df["protein_pocket"].apply(lambda s: int(str(s).split("_")[-1]))
merged_df = merged_df.sort_values("_pnum").reset_index(drop=True)

# Exact 4 MEF-AlloSite feature subsets from official 7-Make_predictions.py
FEATURE_SETS = {
    "gradient_boruta": [
        "Druggability Score", "Number of Alpha Spheres", "Apolar SASA",
        "biopython.csvcharge_at_pH", "_SecondaryStrD1100",
    ],
    "random_boruta": [
        "Score", "Druggability Score", "Number of Alpha Spheres", "Total SASA",
        "Polar SASA", "Apolar SASA", "Volume", "Mean local hydrophobic density",
        "Apolar alpha sphere proportion", "Hydrophobicity score", "Charge score",
        "Proportion of polar atoms", "Alpha sphere density",
        "Cent. of mass - Alpha Sphere max dist", "biopython.csvmw",
        "biopython.csvcharge_at_pH", "QSOSW35", "QSOSW37", "QSOgrant37",
        "_SecondaryStrC2", "_PolarityC1",
    ],
    "adaboosting": [
        "Score", "Number of Alpha Spheres", "Mean alpha sphere radius",
        "Druggability Score", "biopython.csvaromaticty", "biopython.csvisoelectric_point",
    ],
    "gradient_boosting": [
        "Number of Alpha Spheres", "biopython.csvmw", "Druggability Score",
        "QSOgrant34", "Score", "QSOgrant23", "Mean local hydrophobic density",
        "QSOgrant35", "QSOSW17", "QSOSW23", "QSOgrant17", "Volume", "QSOSW35",
        "GG", "_SecondaryStrD1075", "QR", "biopython.csvcharge_at_pH",
        "Flexibility", "biopython.csvaromaticty", "Mean alpha sphere radius",
        "biopython.csvinstability",
    ],
}

unique_selected_cols = sorted(
    {col for cols in FEATURE_SETS.values() for col in cols}
)
kgap_cols = set(math_df.columns) - {"protein_pocket"} if math_df is not None else set()
n_selected_from_kgap = sum(1 for col in unique_selected_cols if col in kgap_cols)
nan_counts_per_subset = {
    fname: int(merged_df.reindex(columns=cols).isna().sum().sum())
    for fname, cols in FEATURE_SETS.items()
}

# Step 4: Score with all 12 official MEF-AlloSite AutoGluon 0.6.2 models (3 repeats x 4 feature sets)
models_root = mef_repo / "AutogluonModels"
repeat_probs = []
n_models_loaded = 0
for rep in range(3):
    rep_preds = []
    for fname, cols in FEATURE_SETS.items():
        mdir = models_root / f"provided_{rep}_{fname}"
        predictor = TabularPredictor.load(str(mdir))
        n_models_loaded += 1
        sub_df = merged_df.reindex(columns=cols)
        proba = predictor.predict_proba(sub_df)
        pos_col = 1 if 1 in proba.columns else proba.columns[-1]
        rep_preds.append(np.asarray(proba[pos_col].to_numpy(dtype=float), dtype=np.float64))
    repeat_probs.append(np.mean(rep_preds, axis=0))

mean_probs = np.mean(repeat_probs, axis=0)

pockets_out = []
for row_i, pnum in enumerate(merged_df["_pnum"].tolist()):
    prob = float(mean_probs[row_i])
    if not math.isfinite(prob):
        prob = 0.0
    pockets_out.append(
        {
            "pocket_id": int(pnum),
            "probability": prob,
            "residues": pocket_residues_map.get(int(pnum), []),
        }
    )

pockets_out.sort(key=lambda item: (-item["probability"], item["pocket_id"]))
diagnostics = {
    "mathfeature_present": True,
    "kgap_returncode": kgap_returncode,
    "n_merged_cols": int(len(merged_df.columns) - 1),
    "n_unique_selected_features": int(len(unique_selected_cols)),
    "n_selected_features_from_kgap": int(n_selected_from_kgap),
    "n_nan_feature_cells_per_subset": nan_counts_per_subset,
    "n_models_loaded": int(n_models_loaded),
}
out_json.write_text(
    json.dumps(
        {
            "n_pockets": len(pockets_out),
            "pockets": pockets_out,
            "diagnostics": diagnostics,
        }
    ),
    encoding="utf-8",
)
"""
)


def parse_mef_allosite_payload(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Convert MEF-AlloSite JSON output into finite per-residue probabilities."""
    scores = np.zeros(n_residues, dtype=np.float64)
    pockets = payload.get("pockets") or []
    if not pockets:
        return scores

    lookup = build_pdb_residue_lookup(residue_map)
    for item in pockets:
        prob = float(item.get("probability", 0.0))
        if not math.isfinite(prob) or prob <= 0.0:
            continue
        for entry in item.get("residues") or []:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            ch = str(entry[0]).strip()
            try:
                rs = int(entry[1])
            except (TypeError, ValueError):
                continue
            orig_idx = lookup.get((ch, rs, ""))
            if orig_idx is not None and prob > scores[orig_idx]:
                scores[orig_idx] = prob

    return np.where(np.isfinite(scores), scores, 0.0)


class MEFAlloSiteSolver:
    """Official ``yauz3/MEF-AlloSite`` Hybrid ``H-CMD`` 3-way AutoGluon solver (Ugurlu et al. 2024)."""

    def __init__(
        self,
        *,
        docker_image: str | None = None,
        native_python: Path | None = None,
        repo_dir: Path | None = None,
        mathfeature_dir: Path | None = None,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 0.102290,
    ) -> None:
        self._docker_image = docker_image or os.environ.get("MEF_ALLOSITE_DOCKER_IMAGE", "allostery/mef-allosite:py37")
        remote_root = resolve_remote_config().root
        self._remote_root = remote_root
        self._native_python = _resolve_native_env_python(
            "mef_allosite", "MEF_ALLOSITE_PYTHON", native_python, remote_root
        )
        self._repo_dir = _resolve_provisioned_repo("MEF-AlloSite", repo_dir, remote_root)
        self._mathfeature_dir = _resolve_provisioned_repo("MathFeature", mathfeature_dir, remote_root)
        self._canonicalize = bool(canonicalize_se3)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        execution_backend = "native_linux" if self._native_python.exists() else "docker_fallback"
        self.metadata = SolverMetadata(
            solver_name="mef_allosite",
            family="automl_feature_hybrid",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CMD",
            hardware_tier="classical_cpu_gpu",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="ASD_Huang90_FPocket_SeqDesc_AutoGluon_0_6_2",
            leakage_clean_targets=get_leakage_clean_targets("mef_allosite"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "tool": (
                    "yauz3/MEF-AlloSite (FPocket 4.0.2 + Biopython/PyBioMed/MathFeature + "
                    "12 official AutoGluon 0.6.2 models)"
                ),
                "hybrid_composition": (
                    "3-way H-CMD: Classical(FPocket 4.0.2) + ML(GBDT/ET/KNN) + DL(NeuralNetFastAI/NeuralNetTorch)"
                ),
                "empirical_hcmd_audit": (
                    "11/12 official AutoGluon 0.6.2 WeightedEnsemble_L2 checkpoints assign "
                    "nonzero weight to NeuralNetTorch/NeuralNetFastAI "
                    "(mean NN weight 0.2933, range 0.0000-0.8667)."
                ),
                "citation": "Ugurlu, McDonald & He (2024), J. Cheminform. 16:124, DOI: 10.1186/s13321-024-00882-5",
                "n_ensemble_models": 12,
                "model_count_note": (
                    "Official repository ships 12 checkpoints (3 repeats x 4 feature subsets), not 15."
                ),
                "feature_subsets": ["gradient_boruta", "random_boruta", "adaboosting", "gradient_boosting"],
                "repeats": 3,
                "mathfeature_diagnostics_note": (
                    "Bonidia/MathFeature Kgap.py runs fail-fast (check=True) for full 9,461-column "
                    "parity; 0/36 model-selected features originate from Kgap.py "
                    "(GG/QR come from PyBioMed dipeptide composition)."
                ),
                "execution_backend": execution_backend,
                "docker_image": self._docker_image,
                "deterministic_alpha_sphere_volume": self._canonicalize,
                "raw_native_se3_drift_ref": ("1YH2 (seed=42; 0.102290 raw SE(3)+perm vs 0.00e+00 canonicalized)"),
                "canonicalized_for_se3": self._canonicalize,
                "checkpoint_sha256": get_model_checkpoint_sha256("mef_allosite"),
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        n = len(structure.residues)
        if n == 0:
            raise ValueError("MEFAlloSiteSolver requires a non-empty CleanedStructure.")
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "MEFAlloSiteSolver requires all-atom heavy coordinates for FPocket (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        if not (self._repo_dir / "AutogluonModels").exists():
            raise FileNotFoundError(
                f"MEF-AlloSite repo/checkpoints not found at {self._repo_dir}. "
                f"Provision MEF-AlloSite under ALLOSTERY_TOOLS_DIR / ALLOSTERY_REMOTE_ROOT "
                f"with native env '{self._native_python}' (or Docker fallback '{self._docker_image}')."
            )
        kgap_script = self._mathfeature_dir / "methods" / "Kgap.py"
        if not kgap_script.exists():
            raise FileNotFoundError(
                f"Bonidia/MathFeature Kgap.py not found at {kgap_script}. "
                "Provision MathFeature under ALLOSTERY_TOOLS_DIR/repos/MathFeature "
                "(or ALLOSTERY_REMOTE_ROOT/tools/MathFeature); refusing silent skip."
            )

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure

        with tempfile.TemporaryDirectory(prefix="mef_allosite_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "target.pdb"
            worker_py = tmp / "run_mef_allosite.py"
            out_json = tmp / "mef_allosite_out.json"
            residue_map = write_cleaned_pdb(
                work_struct,
                pdb_path,
                sequential_resseq=True,
                preserve_order=not self._canonicalize,
            )
            worker_py.write_text(_MEF_ALLOSITE_WORKER_SCRIPT, encoding="utf-8")

            if self._native_python.exists():
                env_bin = str(self._native_python.parent)
                orig_path = os.environ.get("PATH", "")
                extra_env = {"PATH": f"{env_bin}:{orig_path}" if orig_path else env_bin}
                effective_timeout = resolve_solver_timeout_sec(self._timeout_sec)
                proc = subprocess.run(
                    [
                        str(self._native_python),
                        str(worker_py),
                        str(self._repo_dir),
                        str(self._mathfeature_dir),
                        str(pdb_path),
                        "1" if self._canonicalize else "0",
                        str(out_json),
                    ],
                    cwd=tmpdir,
                    env=ml_cache_env(extra_env, root=self._remote_root),
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    start_new_session=True,
                    check=False,
                )
                if proc.returncode != 0 or not out_json.exists():
                    raise RuntimeError(
                        f"MEF-AlloSite native worker failed (exit {proc.returncode}) on {structure.pdb_id}: "
                        f"{(proc.stderr or proc.stdout).strip()[-800:]}"
                    )
            else:
                mounts: list[tuple[Path, str, str]] = [
                    (self._repo_dir, "/opt/mef", "ro"),
                    (self._mathfeature_dir, "/opt/mathfeature", "ro"),
                ]
                proc = run_docker_worker(
                    solver_slug="mef-allosite",
                    docker_image=self._docker_image,
                    work_dir=tmp,
                    mounts=mounts,
                    container_args=[
                        "python",
                        "/work/run_mef_allosite.py",
                        "/opt/mef",
                        "/opt/mathfeature",
                        "/work/target.pdb",
                        "1" if self._canonicalize else "0",
                        "/work/mef_allosite_out.json",
                    ],
                    timeout_sec=self._timeout_sec,
                )
                if proc.returncode != 0 or not out_json.exists():
                    raise RuntimeError(
                        f"MEF-AlloSite Docker worker failed (exit {proc.returncode}) on {structure.pdb_id}: "
                        f"{(proc.stderr or proc.stdout).strip()[-800:]}"
                    )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores = parse_mef_allosite_payload(payload, residue_map, n)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


__all__ = [
    "AlloPredSolver",
    "DeepAlloSolver",
    "DeepPocketSolver",
    "IFSiteSolver",
    "MEFAlloSiteSolver",
    "build_backbone_coords_per_chain",
    "deterministic_fpocket_volume",
    "map_allopred_pocket_scores",
    "parse_deeppocket_payload",
    "parse_fpocket_19_features",
    "parse_fpocket_pocket_residues",
    "parse_mef_allosite_payload",
    "project_pocket_scores_to_residues",
]
