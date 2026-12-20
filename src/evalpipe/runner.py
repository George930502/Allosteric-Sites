"""End-to-end solver evaluation runner and core single-target orchestration.

Architectural invariants:
- ``evalpipe`` NEVER statically imports ``allostery`` or ``submissions``.
- Solvers are loaded dynamically via ``importlib`` from ``path/to/file.py:ClassName``
  or ``pkg.module:ClassName`` specs.
- Zero ground-truth leakage: solvers receive ONLY cleaned apo ``CleanedStructure``,
  ``GraphBundle``, ``orthosteric_keys``, and ``seed``.
- Fixed Full Denominator: solver failures (``failed_crash``, ``failed_stall``,
  ``failed_compute_ceiling``, ``failed_degenerate``) or mismatched residue keys are
  NEVER dropped; they are scored with ``pr_auc=0.0``, ``auroc=0.5``, ``max_ji_top5=0.0``.
"""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial import cKDTree

from evalpipe._validation import (
    loads_json_no_duplicate_keys as _loads_json_no_duplicate_keys,
)
from evalpipe._validation import (
    validate_strict_int as _validate_strict_int,
)
from evalpipe._validation import (
    validate_target_ids_selection,
)
from evalpipe._version import HARNESS_VERSION
from evalpipe.connectivity import validate_connectivity_matrix
from evalpipe.contract import (
    CRASH_FAILURE_STATUSES,
    FAILED_STATUSES,
    STOCHASTIC_QUANTUM_MODES,
    TIMEOUT_FAILURE_STATUSES,
    AllostericSolver,
    BenchmarkTier,
    EvaluationRunReport,
    SolverMetadata,
    SolverOutput,
    TargetEvalRecord,
    TargetFailureStatus,
)
from evalpipe.controls import (
    negative_control_1_random_background,
    negative_control_2a_matched_surface_patches,
    null_n1_maslov_sneppen,
    null_n2_distance_shell_shuffle,
    null_n4_random_seed_patches,
)
from evalpipe.hygiene import (
    AA3_TO_1,
    MODIFIED_AA_MAP,
    STANDARD_AA,
    CleanedStructure,
    GraphBundle,
    align_sequences_nw,
    build_structural_graph,
    compute_preprocessing_covariates,
    load_and_clean_structure_with_atoms,
    parse_mmcif_atoms,
)
from evalpipe.invariance import (
    align_block_assignments,
    align_solver_output,
    run_se3_permutation_invariance_check,
    verify_premeasurement_artifact_invariance,
    verify_stage2_hardware_invariance,
)
from evalpipe.manifests import (
    compute_sha256,
    entry_seq_bounds,
    kabsch_weighted,
    load_manifest,
    verify_manifest_hashes,
)
from evalpipe.metrics import (
    compute_auroc,
    compute_enrichment_factor,
    compute_pr_auc,
    evaluate_top5_hits,
)
from evalpipe.models import BenchmarkEntry, TierManifest
from evalpipe.projection import (
    build_surface_and_distal_mask,
    compute_coarse_block_diagnostics,
    compute_oracle_ceiling_max_ji,
    extract_native_discrete_pocket_sites,
    project_cleaned_structure,
    project_symmetry_collapsed_top5_sites,
)
from evalpipe.stats import paired_wilcoxon_signed_rank
from evalpipe.watchdog import (
    DEFAULT_STALL_TIMEOUT_SEC,
    DEFAULT_TIMEOUT_SEC,
    SolverComputeCeilingError,
    SolverStallError,
    run_solver_with_watchdog,
)

MANIFEST_REL_PATHS: dict[str, str] = {
    "tier1_dev": "data/benchmarks/tier1_dev.json",
    "tier2_holdout": "data/benchmarks/tier2_holdout.json",
    "tier3_challenge": "data/benchmarks/tier3_challenge.json",
    "aux_rigid_negatives": "data/benchmarks/aux_rigid_negatives.json",
    "aux_kinase_allostery": "data/benchmarks/aux_kinase_allostery.json",
}


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _git_provenance(root: Path) -> tuple[str, bool]:
    """Return ``(git_commit_sha, git_dirty)`` cleanly without raising."""
    sha = "unknown"
    dirty = False
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            sha = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except Exception:
        pass
    return sha, dirty


def _enforce_holdout_guard(
    tier: str,
    *,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
) -> None:
    """Enforce Holdout Anti-Peeking Guard on locked benchmark tiers."""
    if tier not in MANIFEST_REL_PATHS:
        raise ValueError(f"Unknown tier '{tier}'. Valid tiers: {sorted(MANIFEST_REL_PATHS.keys())}")
    if tier == "tier2_holdout" and not confirm_one_shot_holdout:
        raise PermissionError(
            "tier2_holdout is a ONE-SHOT BLIND HOLDOUT tier. "
            "Pass --confirm-one-shot-holdout (or confirm_one_shot_holdout=True) ONLY after "
            "freezing all hyperparameters and recording git + solver provenance."
        )
    if tier == "tier3_challenge" and not unlock_tier3:
        raise PermissionError(
            "tier3_challenge is locked by default. "
            "Pass --unlock-tier3 (or unlock_tier3=True) to evaluate Tier 3 challenge targets."
        )


def _load_and_verify_tier_manifest(
    root: Path,
    tier: str,
) -> tuple[TierManifest, str, dict[str, str]]:
    """Verify manifest_hashes.json (5/5 OK) and load the requested tier manifest."""
    hashes_path = root / "data" / "benchmarks" / "manifest_hashes.json"
    if not hashes_path.exists():
        raise FileNotFoundError(f"Missing manifest hashes file: {hashes_path}")

    verify_results = verify_manifest_hashes(hashes_path, base_dir=root)
    if not verify_results or not all(verify_results.values()):
        failed = [k for k, ok in verify_results.items() if not ok]
        raise RuntimeError(
            f"Benchmark manifest hash verification failed ({sum(verify_results.values())}/{len(verify_results)} OK): {failed}"
        )

    raw_hashes = _loads_json_no_duplicate_keys(hashes_path.read_text(encoding="utf-8"))
    mapping = raw_hashes["files"] if isinstance(raw_hashes, dict) and "files" in raw_hashes else raw_hashes
    if not isinstance(mapping, dict):
        raise RuntimeError(f"Malformed manifest_hashes.json (expected mapping): {hashes_path}")
    manifest_hashes = {str(k): str(v) for k, v in mapping.items()}
    rel_path = MANIFEST_REL_PATHS[tier]
    if (
        rel_path not in verify_results
        or not verify_results[rel_path]
        or rel_path not in manifest_hashes
        or not manifest_hashes[rel_path]
    ):
        raise RuntimeError(f"Requested tier '{tier}' ({rel_path}) is missing from or unverified in {hashes_path}.")
    manifest_path = root / rel_path
    manifest_sha = manifest_hashes[rel_path]
    manifest = load_manifest(manifest_path)
    return manifest, manifest_sha, manifest_hashes


def load_solver(spec: str, *, base_dir: Path | None = None) -> tuple[AllostericSolver, str]:
    """Dynamically load a solver from ``path/to/file.py:ClassName`` or ``pkg.module:ClassName``.

    Instantiates ``ClassName()`` with zero arguments, verifies runtime compliance with
    ``AllostericSolver`` and ``SolverMetadata``, and returns ``(solver, source_file_sha256)``.
    """
    if ":" not in spec:
        raise ValueError(
            f"Invalid solver spec '{spec}'. Expected 'path/to/file.py:ClassName' or 'pkg.module:ClassName'."
        )
    target_ref, class_name = spec.rsplit(":", 1)
    target_ref = target_ref.strip()
    class_name = class_name.strip()
    if not target_ref or not class_name:
        raise ValueError(f"Invalid solver spec '{spec}'. Both module/file path and ClassName must be non-empty.")

    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    candidate_path = Path(target_ref)
    if not candidate_path.is_absolute() and not candidate_path.exists():
        alt_path = root / target_ref
        if alt_path.exists():
            candidate_path = alt_path

    source_sha256 = ""
    if target_ref.endswith(".py") or candidate_path.is_file():
        if not candidate_path.exists():
            raise FileNotFoundError(f"Solver file not found: {candidate_path}")
        resolved_file = candidate_path.resolve()
        source_sha256 = compute_sha256(resolved_file)
        mod_name = f"_evalpipe_dynamic_solver_{source_sha256[:16]}"
        module_spec = importlib.util.spec_from_file_location(mod_name, str(resolved_file))
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Could not create module spec for {resolved_file}")
        mod = importlib.util.module_from_spec(module_spec)
        sys.modules[mod_name] = mod
        module_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target_ref)
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).is_file():
            source_sha256 = compute_sha256(mod_file)

    if not hasattr(mod, class_name):
        raise AttributeError(f"Class '{class_name}' not found in '{target_ref}'.")
    cls = getattr(mod, class_name)
    obj = cls()

    if not isinstance(obj, AllostericSolver):
        raise TypeError(
            f"Loaded object '{spec}' does not satisfy AllostericSolver protocol "
            "(requires 'metadata: SolverMetadata' and 'solve(structure, graph, orthosteric_keys, *, seed=42)')."
        )
    if not isinstance(getattr(obj, "metadata", None), SolverMetadata):
        raise TypeError(f"Loaded solver '{spec}' has invalid metadata (must be evalpipe.contract.SolverMetadata).")
    return obj, source_sha256


def _summarize_control2a(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep all scientific Control 2A diagnostics while omitting bulky per-patch index lists."""
    keep_keys = (
        "obs_mean",
        "null_mean",
        "null_sd",
        "z_score",
        "p_empirical",
        "patch_null_mean",
        "patch_null_sd",
        "patch_z_score",
        "p_empirical_contiguous_patch",
        "primary_p_method",
        "p_primary",
        "mwu_uncalibrated_diagnostic",
        "n_patch_null_draws",
        "mwu_primary_method",
        "mwu_p_greater",
        "mwu_p_two_sided",
        "cliffs_delta",
        "n_bank_patches",
        "max_bank_ji_observed",
        "n_eligible_residues",
        "n_perm_pool_residues",
        "patch_size",
        "site_sizes",
        "n_allosteric_sites",
        "patch_null_strategy",
        "n_secondary_excluded",
        "target_dist_to_ortho_A",
        "bank_mean_dist_A",
        "mean_dist_gap_A",
        "distance_matched_valid",
        "dist_shell_mwu_p_greater",
        "dist_shell_n_residues",
        "dist_shell_tol_A",
        "tolerance_level_used",
        "relaxation_warning",
        "n_draws",
        "seed",
    )
    return {k: raw[k] for k in keep_keys if k in raw}


def _summarize_connectivity_validation(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep connectivity validation axes without large per-residue vectors."""
    raw_a4 = raw.get("axis4")
    axis4: dict[str, Any] | None = dict(raw_a4) if isinstance(raw_a4, dict) else None
    if axis4 is not None:
        axis4.pop("cfb_scores", None)
    return {
        "n_residues": raw.get("n_residues"),
        "n_nonfinite": raw.get("n_nonfinite"),
        "axes_evaluated": raw.get("axes_evaluated"),
        "axis1": raw.get("axis1"),
        "axis2": raw.get("axis2"),
        "axis3": raw.get("axis3"),
        "axis4": axis4,
        "all_axes_passed": raw.get("all_axes_passed"),
    }


def _summarize_null_replicates(
    n_replicates: int,
    pr_aucs: list[float],
    aurocs: list[float],
    n_failed: int,
    *,
    obs_pr_auc: float | None = None,
    obs_auroc: float | None = None,
) -> dict[str, Any]:
    """Compute per-target PR-AUC + AUROC null means, SDs, deltas, and z-scores."""
    if not pr_aucs:
        return {
            "n_replicates": int(n_replicates),
            "n_null_ok": 0,
            "n_null_failed": int(n_failed),
            "mean_pr_auc": None,
            "sd_pr_auc": None,
            "delta_pr_auc": None,
            "z_pr_auc": None,
            "mean_auroc": None,
            "sd_auroc": None,
            "delta_auroc": None,
            "z_auroc": None,
            "evaluated": False,
        }
    pr_arr = np.asarray(pr_aucs, dtype=np.float64)
    au_arr = np.asarray(aurocs, dtype=np.float64)
    mean_pr = float(np.mean(pr_arr))
    sd_pr = float(np.std(pr_arr, ddof=1)) if pr_arr.size >= 2 else 0.0
    mean_au = float(np.mean(au_arr))
    sd_au = float(np.std(au_arr, ddof=1)) if au_arr.size >= 2 else 0.0
    delta_pr = float(obs_pr_auc - mean_pr) if obs_pr_auc is not None else None
    delta_au = float(obs_auroc - mean_au) if obs_auroc is not None else None
    z_pr = float((obs_pr_auc - mean_pr) / sd_pr) if (obs_pr_auc is not None and sd_pr > 1e-12) else None
    z_au = float((obs_auroc - mean_au) / sd_au) if (obs_auroc is not None and sd_au > 1e-12) else None
    return {
        "n_replicates": int(n_replicates),
        "n_null_ok": len(pr_aucs),
        "n_null_failed": int(n_failed),
        "mean_pr_auc": mean_pr,
        "sd_pr_auc": sd_pr,
        "delta_pr_auc": delta_pr,
        "z_pr_auc": z_pr,
        "mean_auroc": mean_au,
        "sd_auroc": sd_au,
        "delta_auroc": delta_au,
        "z_auroc": z_au,
        "evaluated": True,
    }


def _run_full_mode_nulls(
    structure: CleanedStructure,
    graph: GraphBundle,
    entry: BenchmarkEntry,
    ortho_idx: list[int],
    allo_idx: list[int],
    surface_mask: list[bool],
    solver: AllostericSolver | None,
    *,
    seed: int,
    n_replicates: int | None = None,
    n_replicates_graph: int = 25,
    n_replicates_seed: int = 10,
    obs_pr_auc: float | None = None,
    obs_auroc: float | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run Nulls N1, N2, and (if orthosteric-seeded) N4 diagnostics in full mode (Protocol v3.5).

    Uses ``GraphBundle.with_weights(...)`` so ``eps_matrix`` and ``noncovalent_mask``
    stay physically synchronized with rewired ``weight_matrix`` across all N1/N2 replicates,
    gates N1/N2 on ``consumes_canonical_graph``, and co-reports both PR-AUC and AUROC
    means, SDs, deltas, and z-scores.
    """
    eff_graph_reps = int(n_replicates) if n_replicates is not None else int(n_replicates_graph)
    eff_seed_reps = int(n_replicates) if n_replicates is not None else int(n_replicates_seed)
    nulls_out: dict[str, Any] = {}
    allo_set = set(entry.allosteric_residues_distal or entry.allosteric_residues)
    secondary_set = set(entry.known_secondary_allosteric_residues) - allo_set
    secondary_keys = sorted(secondary_set)
    secondary_mask = np.asarray([r.key in secondary_set for r in structure.residues], dtype=bool)
    labels_all = np.asarray([1 if r.key in allo_set else 0 for r in structure.residues], dtype=int)
    uses_seed = solver.metadata.uses_orthosteric_seed if solver is not None else False
    effective_ortho_default = list(entry.orthosteric_residues) if uses_seed else []

    if solver is None:
        offline_na = {
            "n_replicates": 0,
            "mean_pr_auc": None,
            "mean_auroc": None,
            "evaluated": False,
            "not_applicable_reason": "external_predictions_offline",
        }
        nulls_out["N1_maslov_sneppen"] = dict(offline_na)
        nulls_out["N2_distance_shell_shuffle"] = dict(offline_na)
        nulls_out["N4_random_seed_patches"] = dict(offline_na)
        return nulls_out

    def _score_null_metrics(g_mod: GraphBundle, ortho_override: list[str]) -> tuple[float | None, float | None, bool]:
        try:
            out = run_solver_with_watchdog(
                solver,
                structure,
                g_mod,
                list(ortho_override),
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
            )
            out_valid = SolverOutput.model_validate(out)
            sc, _ = align_solver_output(structure, out_valid)
            proj = project_cleaned_structure(
                structure,
                sc,
                ortho_keys=entry.orthosteric_residues,
                exclude_keys=secondary_keys,
            )
            dmask = np.asarray(proj.distal_mask, dtype=bool) & (~secondary_mask)
            d_scores = np.asarray(proj.per_residue_scores, dtype=float)[dmask]
            d_labels = labels_all[dmask]
            return compute_pr_auc(d_scores, d_labels), compute_auroc(d_scores, d_labels), False
        except Exception:
            return None, None, True

    # Run canonical GraphBundle nulls N1/N2 for live solvers that consume canonical GraphBundle.
    consumes_canon = (
        bool(solver.metadata.consumes_canonical_graph)
        if solver.metadata.consumes_canonical_graph is not None
        else (not solver.metadata.uses_custom_graph)
    )
    run_graph_nulls = consumes_canon and (solver.metadata.paradigm != "sanity_control")
    if not run_graph_nulls or eff_graph_reps <= 0:
        reason = "n_replicates == 0" if run_graph_nulls else "ignores canonical GraphBundle"
        na_null = {
            "n_replicates": 0,
            "mean_pr_auc": None,
            "mean_auroc": None,
            "evaluated": False,
            "not_applicable_reason": reason,
        }
        nulls_out["N1_maslov_sneppen"] = dict(na_null)
        nulls_out["N2_distance_shell_shuffle"] = dict(na_null)
    else:
        n1_mats = null_n1_maslov_sneppen(
            graph.weight_matrix,
            graph.backbone_mask,
            n_replicates=eff_graph_reps,
            swaps_per_edge=2,
            seed=seed,
        )
        n1_pr_aucs: list[float] = []
        n1_aurocs: list[float] = []
        n1_failed = 0
        for w_rep in n1_mats:
            g_rep = graph.with_weights(w_rep)
            pr_v, au_v, failed = _score_null_metrics(g_rep, effective_ortho_default)
            if failed:
                n1_failed += 1
            elif pr_v is not None and au_v is not None:
                n1_pr_aucs.append(pr_v)
                n1_aurocs.append(au_v)
        nulls_out["N1_maslov_sneppen"] = _summarize_null_replicates(
            len(n1_mats),
            n1_pr_aucs,
            n1_aurocs,
            n1_failed,
            obs_pr_auc=obs_pr_auc,
            obs_auroc=obs_auroc,
        )

        n2_mats = null_n2_distance_shell_shuffle(
            graph.weight_matrix,
            structure.ca_dmat,
            graph.backbone_mask,
            shell_width=1.0,
            n_replicates=eff_graph_reps,
            seed=seed + 100,
        )
        n2_pr_aucs: list[float] = []
        n2_aurocs: list[float] = []
        n2_failed = 0
        for w_rep in n2_mats:
            g_rep = graph.with_weights(w_rep)
            pr_v, au_v, failed = _score_null_metrics(g_rep, effective_ortho_default)
            if failed:
                n2_failed += 1
            elif pr_v is not None and au_v is not None:
                n2_pr_aucs.append(pr_v)
                n2_aurocs.append(au_v)
        nulls_out["N2_distance_shell_shuffle"] = _summarize_null_replicates(
            len(n2_mats),
            n2_pr_aucs,
            n2_aurocs,
            n2_failed,
            obs_pr_auc=obs_pr_auc,
            obs_auroc=obs_auroc,
        )

    # N4: Random-seed patches (only when orthosteric-seeded)
    if uses_seed and ortho_idx:
        if eff_seed_reps <= 0:
            nulls_out["N4_random_seed_patches"] = {
                "n_replicates": 0,
                "mean_pr_auc": None,
                "mean_auroc": None,
                "evaluated": False,
                "not_applicable_reason": "n_replicates == 0",
            }
        else:
            surf_indices = [i for i, flag in enumerate(surface_mask) if flag]
            n4_res = null_n4_random_seed_patches(
                surf_indices,
                structure.ca_coords,
                structure.ca_neighbors_10a_array,
                ortho_idx,
                allo_idx,
                n_replicates=eff_seed_reps,
                seed=seed + 200,
            )
            n4_pr_aucs: list[float] = []
            n4_aurocs: list[float] = []
            n4_failed = 0
            for patch in n4_res["patches"]:
                patch_keys = [structure.residues[i].key for i in patch]
                pr_v, au_v, failed = _score_null_metrics(graph, patch_keys)
                if failed:
                    n4_failed += 1
                elif pr_v is not None and au_v is not None:
                    n4_pr_aucs.append(pr_v)
                    n4_aurocs.append(au_v)
            nulls_out["N4_random_seed_patches"] = _summarize_null_replicates(
                int(n4_res["n_patches"]),
                n4_pr_aucs,
                n4_aurocs,
                n4_failed,
                obs_pr_auc=obs_pr_auc,
                obs_auroc=obs_auroc,
            )

    return nulls_out


def _match_chain_ca_pairs(
    holo_chain_res: list[tuple[str, str, np.ndarray]],
    apo_chain_res: list[tuple[str, str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Match Cα coordinates between one holo chain and one apo chain via exact seq_id or NW alignment.

    Each residue tuple is ``(seq_tok, aa1, ca_xyz)``. Returns ``(holo_ca, apo_ca, seq_id)``.
    """
    holo_by_tok = {tok: idx for idx, (tok, _, _) in enumerate(holo_chain_res)}
    exact_h: list[np.ndarray] = []
    exact_a: list[np.ndarray] = []
    exact_aa_match = 0
    for tok, aa_a, xyz_a in apo_chain_res:
        h_idx = holo_by_tok.get(tok)
        if h_idx is not None:
            exact_h.append(holo_chain_res[h_idx][2])
            exact_a.append(xyz_a)
            if holo_chain_res[h_idx][1] == aa_a:
                exact_aa_match += 1

    min_len = min(len(holo_chain_res), len(apo_chain_res))
    if len(exact_h) >= 3 and min_len > 0:
        seq_id_exact = float(exact_aa_match) / float(len(exact_h))
        if seq_id_exact >= 0.50:
            return (
                np.asarray(exact_h, dtype=np.float64),
                np.asarray(exact_a, dtype=np.float64),
                seq_id_exact,
            )

    if min_len < 3:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), 0.0

    seq_h = "".join(aa for _, aa, _ in holo_chain_res)
    seq_a = "".join(aa for _, aa, _ in apo_chain_res)
    aligned_pairs, n_matches = align_sequences_nw(seq_h, seq_a)
    seq_id = float(n_matches) / float(min_len)
    if len(aligned_pairs) < 3 or seq_id < 0.50:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), seq_id

    nw_h = np.asarray([holo_chain_res[i][2] for i, _ in aligned_pairs], dtype=np.float64)
    nw_a = np.asarray([apo_chain_res[j][2] for _, j in aligned_pairs], dtype=np.float64)
    return nw_h, nw_a, seq_id


def _extract_holo_ligand_in_apo_frame(
    entry: BenchmarkEntry,
    apo_structure: CleanedStructure,
    base_dir: Path,
) -> list[np.ndarray] | None:
    """Extract per-instance holo allosteric ligand heavy atoms aligned to the apo frame.

    Groups ligand atoms by ``(auth_asym_id, auth_seq_id, ins_code, comp_id)`` so
    multi-copy symmetric ligands never collapse to an empty oligomer center.
    Performs global Kabsch alignment on 1-to-1 chain matches, per-subunit Kabsch
    alignment across symmetric ``_asm1.cif`` biological assembly copies, and
    Needleman-Wunsch sequence-aligned chain matching when holo and apo chain IDs differ.
    """
    if not entry.holo_cif_path or not entry.allosteric_ligand_comp:
        return None
    holo_path = base_dir / entry.holo_cif_path
    if not holo_path.exists():
        return None
    try:
        target_comp = entry.allosteric_ligand_comp.upper()
        holo_chains = list(entry.holo_chains) if entry.holo_chains else list(entry.apo_chains)
        holo_chain_set = set(holo_chains)
        atoms = parse_mmcif_atoms(holo_path)

        holo_prot_pts_by_chain: dict[str, list[np.ndarray]] = {}
        holo_ca_grouped: dict[str, list[tuple[int, str, str, np.ndarray]]] = {}
        lig_instances_raw: dict[tuple[str, int, str, str], list[np.ndarray]] = {}

        for a in atoms:
            ch = a["asym"]
            comp = a["comp"]
            xyz = np.asarray(a["xyz"], dtype=np.float64)
            mapped_comp: str | None = None
            if a["group"] == "ATOM" and comp in STANDARD_AA:
                mapped_comp = comp
            elif comp in MODIFIED_AA_MAP:
                mapped_comp = MODIFIED_AA_MAP[comp]

            if mapped_comp is not None and ch in holo_chain_set:
                holo_prot_pts_by_chain.setdefault(ch, []).append(xyz)
                if a["atom"] == "CA":
                    aa1 = AA3_TO_1.get(mapped_comp, "X")
                    holo_ca_grouped.setdefault(ch, []).append((a["seq"], a["ins_code"], aa1, xyz))
                continue

            if comp == target_comp and comp != "HOH":
                lig_instances_raw.setdefault((ch, a["seq"], a["ins_code"], comp), []).append(xyz)

        if not lig_instances_raw or not holo_prot_pts_by_chain:
            return None

        chain_trees: dict[str, cKDTree] = {
            ch: cKDTree(np.asarray(pts, dtype=np.float64)) for ch, pts in holo_prot_pts_by_chain.items() if pts
        }
        if not chain_trees:
            return None

        contacting_instances: list[tuple[np.ndarray, str]] = []
        best_overall: tuple[float, np.ndarray, str] | None = None
        for inst_key in sorted(lig_instances_raw.keys()):
            inst_arr = np.asarray(lig_instances_raw[inst_key], dtype=np.float64).reshape(-1, 3)
            best_contact_rank: tuple[int, float, str] | None = None
            primary_contact_ch: str | None = None
            inst_best_d = float("inf")
            inst_best_ch = ""
            for ch, tree in chain_trees.items():
                dists, _ = tree.query(inst_arr, k=1)
                dmin = float(np.min(dists))
                n_contacts = int(np.sum(dists <= 4.5))
                if n_contacts > 0:
                    rank = (-n_contacts, dmin, ch)
                    if best_contact_rank is None or rank < best_contact_rank:
                        best_contact_rank = rank
                        primary_contact_ch = ch
                if dmin < inst_best_d:
                    inst_best_d = dmin
                    inst_best_ch = ch
            if primary_contact_ch is not None:
                contacting_instances.append((inst_arr, primary_contact_ch))
            if best_overall is None or inst_best_d < best_overall[0]:
                best_overall = (inst_best_d, inst_arr, inst_best_ch)

        if not contacting_instances and best_overall is not None:
            contacting_instances.append((best_overall[1], best_overall[2]))
        if not contacting_instances:
            return None

        holo_chain_res: dict[str, list[tuple[str, str, np.ndarray]]] = {}
        for ch, items in holo_ca_grouped.items():
            items.sort(key=lambda t: (t[0], t[1]))
            holo_chain_res[ch] = [(f"{seq}{ins}", aa1, xyz) for seq, ins, aa1, xyz in items]

        apo_chain_res: dict[str, list[tuple[str, str, np.ndarray]]] = {}
        for idx_a, res_a in enumerate(apo_structure.residues):
            tok = f"{res_a.auth_seq_id}{res_a.ins_code}"
            aa1 = AA3_TO_1.get(res_a.comp, "X")
            apo_chain_res.setdefault(res_a.chain, []).append((tok, aa1, apo_structure.ca_coords[idx_a]))

        # Per-subunit homologous Kabsch projection onto all matching apo chains.
        apo_chains = list(apo_structure.chains)
        transformed: list[np.ndarray] = []
        emitted_centroids: list[np.ndarray] = []

        def _append_unique(coords_xform: np.ndarray) -> None:
            c = coords_xform.mean(axis=0)
            if all(float(np.linalg.norm(c - prev)) > 2.0 for prev in emitted_centroids):
                emitted_centroids.append(c)
                transformed.append(coords_xform)

        for h_ch in holo_chains:
            h_res = holo_chain_res.get(h_ch)
            if not h_res or len(h_res) < 3:
                continue
            insts_for_h = [inst for inst, host_ch in contacting_instances if host_ch == h_ch]
            if not insts_for_h:
                continue

            matched_homologs: list[tuple[float, str, np.ndarray, np.ndarray]] = []
            fallback_matches: list[tuple[float, str, np.ndarray, np.ndarray]] = []
            for a_ch in apo_chains:
                a_res = apo_chain_res.get(a_ch)
                if not a_res:
                    continue
                mh, ma, seq_id = _match_chain_ca_pairs(h_res, a_res)
                if mh.shape[0] < 3 or seq_id < 0.50:
                    continue
                is_name_or_asm = (a_ch == h_ch) or (a_ch.split("-", 1)[0] == h_ch)
                if seq_id >= 0.70 or is_name_or_asm:
                    matched_homologs.append((seq_id, a_ch, mh, ma))
                else:
                    fallback_matches.append((seq_id, a_ch, mh, ma))

            if matched_homologs:
                chosen = matched_homologs
            elif fallback_matches:
                fallback_matches.sort(key=lambda item: (-item[0], item[1]))
                chosen = fallback_matches[:1]
            else:
                chosen = []

            for _, _, mh, ma in chosen:
                rot, trans = kabsch_weighted(mh, ma)
                for inst in insts_for_h:
                    _append_unique(inst @ rot.T + trans)

        return transformed if transformed else None
    except Exception:
        return None


def _evaluate_single_target(
    entry: BenchmarkEntry,
    structure: CleanedStructure,
    graph: GraphBundle,
    output: SolverOutput | None,
    *,
    error_message: str | None,
    failure_status: TargetFailureStatus = "failed_crash",
    elapsed_runtime_sec: float | None = None,
    mode: Literal["fast", "full"],
    seed: int,
    base_dir: Path,
    solver: AllostericSolver | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_null_graph_replicates: int = 25,
    n_null_seed_replicates: int = 10,
    save_connectivity_dir: Path | None = None,
    raw_atoms: list[dict[str, Any]] | None = None,
) -> TargetEvalRecord:
    """Run the canonical downstream evaluation pipeline for one target (Protocol v3.5).

    Shared by BOTH ``evaluate_solver`` and ``evaluate_predictions_file`` to guarantee
    bit-for-bit parity, full ``secondary_mask`` chaining across all 4 downstream stages,
    non-overridable harness ``runtime_sec`` accounting, and full connectivity Axis 1-4 wiring.
    """
    is_blind = entry.stratum in ("blind", "rigid_negative") or len(entry.allosteric_residues) == 0
    allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
    ortho_idx = [structure.key_to_idx[k] for k in entry.orthosteric_residues if k in structure.key_to_idx]
    allo_idx = [structure.key_to_idx[k] for k in allo_keys if k in structure.key_to_idx]

    cluster = entry.homolog_cluster if entry.homolog_cluster else entry.uniprot_id
    covariates = compute_preprocessing_covariates(
        structure,
        base_dir / entry.apo_cif_path,
        allo_keys,
        entry.orthosteric_residues,
        entry_notes=entry.notes,
        homolog_cluster=cluster,
        raw_atoms=raw_atoms,
    )

    # Chain known_secondary_allosteric_residues uniformly across all downstream stages.
    allo_set = set(allo_keys)
    secondary_set = set(entry.known_secondary_allosteric_residues) - allo_set
    secondary_keys = sorted(secondary_set)
    secondary_mask = np.asarray([r.key in secondary_set for r in structure.residues], dtype=bool)
    secondary_idx = [i for i, flag in enumerate(secondary_mask) if flag]

    ortho_only_distal_mask, surface_mask_arr, _ = build_surface_and_distal_mask(
        structure.ca_coords,
        structure.heavy_atoms_by_idx,
        structure.rsasa_array,
        structure.ca_neighbors_10a_array,
        ortho_idx,
    )
    eval_distal_mask = ortho_only_distal_mask & (~secondary_mask)
    eligible_mask_arr = eval_distal_mask & surface_mask_arr
    n_secondary_masked = int(np.sum(ortho_only_distal_mask & secondary_mask))

    n_distal_eligible = int(np.sum(eval_distal_mask))
    covariates["n_surface_eligible"] = int(np.sum(eligible_mask_arr))
    covariates["n_secondary_masked"] = n_secondary_masked
    labels_all = np.asarray([1 if r.key in allo_set else 0 for r in structure.residues], dtype=int)
    n_allo_distal = int(np.sum(labels_all[eval_distal_mask])) if not is_blind else 0
    pi_p = float(n_allo_distal / n_distal_eligible) if (not is_blind and n_distal_eligible > 0) else None
    oracle_ceiling_max_ji: float | None = (
        compute_oracle_ceiling_max_ji(
            structure,
            allo_keys,
            ortho_keys=entry.orthosteric_residues,
            exclude_keys=secondary_keys,
            true_sites=entry.allosteric_sites,
        )
        if not is_blind
        else None
    )

    aligned_scores: np.ndarray | None = None
    aligned_cmat: np.ndarray | None = None
    aligned_block_ids: np.ndarray | None = None
    validated_out: SolverOutput | None = None
    compute_breakdown: dict[str, Any] | None = None
    # Harness wall-clock elapsed_runtime_sec is strictly non-overridable in live runs.
    runtime_sec = max(0.0, float(elapsed_runtime_sec)) if elapsed_runtime_sec is not None else 0.0
    if output is not None and error_message is None:
        try:
            validated_out = SolverOutput.model_validate(output)
            aligned_scores, aligned_cmat = align_solver_output(structure, validated_out)
            aligned_block_ids = align_block_assignments(structure, validated_out)
            if validated_out.compute_breakdown is not None:
                compute_breakdown = dict(validated_out.compute_breakdown)
            if elapsed_runtime_sec is None and validated_out.runtime_sec > 0.0:
                runtime_sec = float(validated_out.runtime_sec)
        except Exception as exc:
            error_message = f"SolverOutput validation/alignment failed: {exc}"

    resolved_fail_status: TargetFailureStatus = failure_status
    if error_message is None and aligned_scores is not None and not is_blind:
        distal_gate_scores = aligned_scores[eval_distal_mask]
        if distal_gate_scores.size == 0 or not bool(np.all(np.isfinite(distal_gate_scores))):
            is_degen_distal = True
        else:
            d_min = float(np.min(distal_gate_scores))
            d_max = float(np.max(distal_gate_scores))
            d_ptp = d_max - d_min
            d_mag = max(abs(d_min), abs(d_max))
            is_degen_distal = (d_ptp <= 0.0) or (d_mag > 0.0 and d_ptp <= 1e-12 * d_mag)
        if is_degen_distal:
            error_message = (
                "Degenerate distal score vector (non-finite or constant within relative 1e-12; "
                "scored identically to failure)."
            )
            resolved_fail_status = "failed_degenerate"

    has_holo_ligand = bool(not is_blind and entry.holo_cif_path and entry.allosteric_ligand_comp)
    if error_message is not None or aligned_scores is None:
        return TargetEvalRecord(
            target_id=entry.target_id,
            tier=entry.tier,
            stratum=entry.stratum,
            archetype=entry.archetype,
            apo_pdb=entry.apo_pdb,
            resolution_tier=structure.resolution_tier.value,
            b_factor_valid=structure.b_factor_valid,
            n_residues=len(structure.residues),
            status=resolved_fail_status,
            error_message=error_message or "Unknown solver failure",
            runtime_sec=runtime_sec,
            compute_breakdown=compute_breakdown,
            pr_auc=None if is_blind else 0.0,
            auroc=None if is_blind else 0.5,
            ef_5pct=None if is_blind else 0.0,
            ef_10pct=None if is_blind else 0.0,
            max_ji_top5=None if is_blind else 0.0,
            top1_hit=None if is_blind else False,
            top3_hit=None if is_blind else False,
            top5_hit=None if is_blind else False,
            top1_any_overlap=None if is_blind else False,
            top3_any_overlap=None if is_blind else False,
            top5_any_overlap=None if is_blind else False,
            oracle_ceiling_max_ji=oracle_ceiling_max_ji,
            symmetry_collapsed_max_ji_top5=None if is_blind else 0.0,
            symmetry_collapsed_top5_hit=None if is_blind else False,
            native_pocket_max_ji_top5=None,
            native_pocket_top5_hit=None,
            dca_hit_4a=False if has_holo_ligand else None,
            dcc_hit_10a=False if has_holo_ligand else None,
            pi_p=pi_p,
            n_distal_eligible=n_distal_eligible,
            n_allosteric_distal=n_allo_distal,
            covariates=covariates,
        )

    proj = project_cleaned_structure(
        structure,
        aligned_scores,
        ortho_keys=entry.orthosteric_residues,
        exclude_keys=secondary_keys,
    )

    # Always run Axes 1-2 (<5 ms) when connectivity_matrix is present;
    # run Axes 3-4 only in non-blind full mode with explicit secondary exclusion and relay hubs.
    conn_val: dict[str, Any] | None = None
    if aligned_cmat is not None:
        meta_for_conn = validated_out.metadata if validated_out is not None else None
        is_stoch_q = bool(
            meta_for_conn is not None and meta_for_conn.quantum_execution_mode in STOCHASTIC_QUANTUM_MODES
        )
        sym_tol = 0.05 if is_stoch_q else 1e-6
        k_blocks = meta_for_conn.coarsening_k_blocks if meta_for_conn is not None else None
        relay_hub_idx = [structure.key_to_idx[k] for k in entry.relay_hub_residues if k in structure.key_to_idx]
        raw_conn = validate_connectivity_matrix(
            aligned_cmat,
            structure.ca_dmat,
            ortho_idx,
            allo_idx,
            contact_adj=graph.noncovalent_mask | graph.backbone_mask,
            backbone_mask=graph.backbone_mask,
            residue_keys=[r.key for r in structure.residues],
            relay_hub_indices=relay_hub_idx if relay_hub_idx else None,
            exclude_indices=secondary_idx if secondary_idx else None,
            sym_threshold=sym_tol,
            coarsening_k_blocks=k_blocks,
            evaluate_axes_3_4=(mode == "full" and not is_blind),
        )
        conn_val = _summarize_connectivity_validation(raw_conn)
        if save_connectivity_dir is not None:
            save_connectivity_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                save_connectivity_dir / f"{entry.target_id}.npz",
                cmat=aligned_cmat.astype(np.float64),
                residue_keys=np.asarray([r.key for r in structure.residues], dtype=str),
                ca_dmat=structure.ca_dmat.astype(np.float64),
            )

    if is_blind:
        return TargetEvalRecord(
            target_id=entry.target_id,
            tier=entry.tier,
            stratum=entry.stratum,
            archetype=entry.archetype,
            apo_pdb=entry.apo_pdb,
            resolution_tier=structure.resolution_tier.value,
            b_factor_valid=structure.b_factor_valid,
            n_residues=len(structure.residues),
            status="blind_predicted",
            runtime_sec=runtime_sec,
            compute_breakdown=compute_breakdown,
            n_distal_eligible=n_distal_eligible,
            n_allosteric_distal=0,
            top5_sites=proj.sites,
            connectivity_validation=conn_val,
            covariates=covariates,
        )

    dmask = np.asarray(proj.distal_mask, dtype=bool) & (~secondary_mask)
    distal_scores = np.asarray(proj.per_residue_scores, dtype=np.float64)[dmask]
    distal_labels = labels_all[dmask]

    pr_auc = compute_pr_auc(distal_scores, distal_labels)
    auroc = compute_auroc(distal_scores, distal_labels)
    ef_5pct = compute_enrichment_factor(distal_scores, distal_labels, top_frac=0.05)
    ef_10pct = compute_enrichment_factor(distal_scores, distal_labels, top_frac=0.10)
    holo_lig_atoms = _extract_holo_ligand_in_apo_frame(entry, structure, base_dir)
    ca_coords_by_key = {r.key: structure.ca_coords[i] for i, r in enumerate(structure.residues)}
    hits = evaluate_top5_hits(
        proj.sites,
        allo_keys,
        holo_ligand_atoms=holo_lig_atoms,
        true_sites=entry.allosteric_sites,
        ca_coords_by_key=ca_coords_by_key,
    )

    # Co-reported projection diagnostics: symmetry-collapsed Top-5 & native discrete pocket sites.
    if len(structure.chains) <= 1:
        sym_hits = hits
    else:
        sym_sites = project_symmetry_collapsed_top5_sites(
            structure,
            aligned_scores,
            ortho_keys=entry.orthosteric_residues,
            exclude_keys=secondary_keys,
        )
        sym_hits = evaluate_top5_hits(
            sym_sites,
            allo_keys,
            true_sites=entry.allosteric_sites,
            ca_coords_by_key=ca_coords_by_key,
        )

    native_sites = extract_native_discrete_pocket_sites(
        structure,
        aligned_scores,
        ortho_keys=entry.orthosteric_residues,
        exclude_keys=secondary_keys,
    )
    native_max_ji: float | None = None
    native_top5_hit: bool | None = None
    if native_sites is not None:
        native_hits = evaluate_top5_hits(
            native_sites,
            allo_keys,
            true_sites=entry.allosteric_sites,
            ca_coords_by_key=ca_coords_by_key,
        )
        native_max_ji = float(native_hits["max_ji_top5"])
        native_top5_hit = bool(native_hits["top5_hit"])

    coarse_oracle_pr: float | None = None
    block_recall5: float | None = None
    if aligned_block_ids is not None:
        coarse_oracle_pr, block_recall5 = compute_coarse_block_diagnostics(
            structure,
            aligned_scores,
            aligned_block_ids.tolist(),
            allo_keys,
            ortho_keys=entry.orthosteric_residues,
            exclude_keys=secondary_keys,
        )

    n_draws = 200 if mode == "fast" else 10000
    c1 = negative_control_1_random_background(
        proj.per_residue_scores,
        allo_idx,
        ortho_idx,
        exclude_indices=secondary_idx if secondary_idx else None,
        n_draws=n_draws,
        seed=seed,
    )
    allo_sites_idx: list[list[int]] | None = None
    if entry.allosteric_sites:
        mapped_sites = [
            [structure.key_to_idx[k] for k in s if k in structure.key_to_idx] for s in entry.allosteric_sites
        ]
        valid_mapped = [s for s in mapped_sites if len(s) >= 3]
        if valid_mapped:
            allo_sites_idx = valid_mapped
    c2a_raw = negative_control_2a_matched_surface_patches(
        proj.per_residue_scores,
        structure.ca_coords,
        structure.ca_neighbors_10a_array,
        ortho_idx,
        allo_idx,
        surface_mask=proj.surface_mask,
        ca_dmat=structure.ca_dmat,
        heavy_atoms_by_idx=structure.heavy_atoms_by_idx,
        residue_keys=[r.key for r in structure.residues],
        allo_sites_indices=allo_sites_idx,
        exclude_indices=secondary_idx if secondary_idx else None,
        n_draws=n_draws,
        seed=seed,
    )
    c2a = _summarize_control2a(c2a_raw)

    nulls_out: dict[str, Any] = {}
    if mode == "full":
        nulls_out = _run_full_mode_nulls(
            structure,
            graph,
            entry,
            ortho_idx,
            allo_idx,
            proj.surface_mask,
            solver,
            seed=seed,
            n_replicates_graph=n_null_graph_replicates,
            n_replicates_seed=n_null_seed_replicates,
            obs_pr_auc=float(pr_auc),
            obs_auroc=float(auroc),
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
        )

    return TargetEvalRecord(
        target_id=entry.target_id,
        tier=entry.tier,
        stratum=entry.stratum,
        archetype=entry.archetype,
        apo_pdb=entry.apo_pdb,
        resolution_tier=structure.resolution_tier.value,
        b_factor_valid=structure.b_factor_valid,
        n_residues=len(structure.residues),
        status="ok",
        runtime_sec=runtime_sec,
        compute_breakdown=compute_breakdown,
        pr_auc=float(pr_auc),
        auroc=float(auroc),
        ef_5pct=float(ef_5pct),
        ef_10pct=float(ef_10pct),
        max_ji_top5=float(hits["max_ji_top5"]),
        top1_hit=bool(hits["top1_hit"]),
        top3_hit=bool(hits["top3_hit"]),
        top5_hit=bool(hits["top5_hit"]),
        top1_any_overlap=bool(hits["top1_any_overlap"]),
        top3_any_overlap=bool(hits["top3_any_overlap"]),
        top5_any_overlap=bool(hits["top5_any_overlap"]),
        oracle_ceiling_max_ji=oracle_ceiling_max_ji,
        symmetry_collapsed_max_ji_top5=float(sym_hits["max_ji_top5"]),
        symmetry_collapsed_top5_hit=bool(sym_hits["top5_hit"]),
        native_pocket_max_ji_top5=native_max_ji,
        native_pocket_top5_hit=native_top5_hit,
        coarse_oracle_ceiling_pr_auc=coarse_oracle_pr,
        block_rank_recall_at_5=block_recall5,
        dca_min=hits["dca_min"],
        dcc_min=hits["dcc_min"],
        dca_hit_4a=hits["dca_hit_4a"],
        dcc_hit_10a=hits["dcc_hit_10a"],
        pi_p=pi_p,
        n_distal_eligible=n_distal_eligible,
        n_allosteric_distal=n_allo_distal,
        top5_sites=proj.sites,
        control1=c1,
        control2a=c2a,
        nulls=nulls_out,
        connectivity_validation=conn_val,
        covariates=covariates,
    )


def _summarize_records(records: list[TargetEvalRecord]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute aggregate_summary (overall/preformed/cryptic/by_archetype/by_resolution_tier) and covariate_breakdowns."""

    def _agg(subset: list[TargetEvalRecord]) -> dict[str, Any]:
        scored = [r for r in subset if r.pr_auc is not None and r.auroc is not None]
        n_stall = sum(1 for r in subset if r.status == "failed_stall")
        n_ceiling = sum(1 for r in subset if r.status == "failed_compute_ceiling")
        n_crash = sum(1 for r in subset if r.status in CRASH_FAILURE_STATUSES)
        n_degen = sum(1 for r in subset if r.status == "failed_degenerate")
        n_timeout_compat = sum(1 for r in subset if r.status in TIMEOUT_FAILURE_STATUSES)
        if not scored:
            return {
                "n": 0,
                "n_ok": 0,
                "completion_rate": 0.0,
                "n_failed": sum(1 for r in subset if r.status in FAILED_STATUSES),
                "n_timeout": n_timeout_compat,
                "n_failed_stall": n_stall,
                "n_failed_compute_ceiling": n_ceiling,
                "n_failed_crash": n_crash,
                "n_failed_degenerate": n_degen,
                "mean_pr_auc": None,
                "median_pr_auc": None,
                "mean_auroc": None,
                "mean_ef_5pct": None,
                "mean_ef_10pct": None,
                "mean_max_ji_top5": None,
                "top1_hit_rate": None,
                "top3_hit_rate": None,
                "top5_hit_rate": None,
                "top1_any_overlap_rate": None,
                "top3_any_overlap_rate": None,
                "top5_any_overlap_rate": None,
                "mean_oracle_ceiling_max_ji": None,
                "mean_symmetry_collapsed_max_ji_top5": None,
                "symmetry_collapsed_top5_hit_rate": None,
                "mean_native_pocket_max_ji_top5": None,
                "native_pocket_top5_hit_rate": None,
                "n_native_pocket_evaluated": 0,
                "dca_hit_4a_rate": None,
                "dcc_hit_10a_rate": None,
                "n_holo_evaluated": 0,
                "median_runtime_sec": float(np.median([r.runtime_sec for r in subset])) if subset else 0.0,
                "mean_runtime_sec": float(np.mean([r.runtime_sec for r in subset])) if subset else 0.0,
            }
        pr_vals = [float(r.pr_auc) for r in scored]
        dca_vals = [1.0 if r.dca_hit_4a else 0.0 for r in scored if r.dca_hit_4a is not None]
        dcc_vals = [1.0 if r.dcc_hit_10a else 0.0 for r in scored if r.dcc_hit_10a is not None]
        oracle_vals = [float(r.oracle_ceiling_max_ji) for r in scored if r.oracle_ceiling_max_ji is not None]
        sym_ji_vals = [
            float(r.symmetry_collapsed_max_ji_top5) for r in scored if r.symmetry_collapsed_max_ji_top5 is not None
        ]
        sym_hit_vals = [
            1.0 if r.symmetry_collapsed_top5_hit else 0.0 for r in scored if r.symmetry_collapsed_top5_hit is not None
        ]
        nat_ji_vals = [float(r.native_pocket_max_ji_top5) for r in scored if r.native_pocket_max_ji_top5 is not None]
        nat_hit_vals = [
            1.0 if r.native_pocket_top5_hit else 0.0 for r in scored if r.native_pocket_top5_hit is not None
        ]
        n_ok = sum(1 for r in scored if r.status == "ok")
        runtimes = [float(r.runtime_sec) for r in scored]
        return {
            "n": len(scored),
            "n_ok": n_ok,
            "completion_rate": float(n_ok / len(scored)),
            "n_failed": sum(1 for r in scored if r.status in FAILED_STATUSES),
            "n_timeout": sum(1 for r in scored if r.status in TIMEOUT_FAILURE_STATUSES),
            "n_failed_stall": sum(1 for r in scored if r.status == "failed_stall"),
            "n_failed_compute_ceiling": sum(1 for r in scored if r.status == "failed_compute_ceiling"),
            "n_failed_crash": sum(1 for r in scored if r.status in CRASH_FAILURE_STATUSES),
            "n_failed_degenerate": sum(1 for r in scored if r.status == "failed_degenerate"),
            "mean_pr_auc": float(np.mean(pr_vals)),
            "median_pr_auc": float(np.median(pr_vals)),
            "mean_auroc": float(np.mean([float(r.auroc) for r in scored])),
            "mean_ef_5pct": float(np.mean([float(r.ef_5pct or 0.0) for r in scored])),
            "mean_ef_10pct": float(np.mean([float(r.ef_10pct or 0.0) for r in scored])),
            "mean_max_ji_top5": float(np.mean([float(r.max_ji_top5 or 0.0) for r in scored])),
            "top1_hit_rate": float(np.mean([1.0 if r.top1_hit else 0.0 for r in scored])),
            "top3_hit_rate": float(np.mean([1.0 if r.top3_hit else 0.0 for r in scored])),
            "top5_hit_rate": float(np.mean([1.0 if r.top5_hit else 0.0 for r in scored])),
            "top1_any_overlap_rate": float(np.mean([1.0 if r.top1_any_overlap else 0.0 for r in scored])),
            "top3_any_overlap_rate": float(np.mean([1.0 if r.top3_any_overlap else 0.0 for r in scored])),
            "top5_any_overlap_rate": float(np.mean([1.0 if r.top5_any_overlap else 0.0 for r in scored])),
            "mean_oracle_ceiling_max_ji": float(np.mean(oracle_vals)) if oracle_vals else None,
            "mean_symmetry_collapsed_max_ji_top5": (float(np.mean(sym_ji_vals)) if sym_ji_vals else None),
            "symmetry_collapsed_top5_hit_rate": (float(np.mean(sym_hit_vals)) if sym_hit_vals else None),
            "mean_native_pocket_max_ji_top5": float(np.mean(nat_ji_vals)) if nat_ji_vals else None,
            "native_pocket_top5_hit_rate": float(np.mean(nat_hit_vals)) if nat_hit_vals else None,
            "n_native_pocket_evaluated": len(nat_ji_vals),
            "dca_hit_4a_rate": float(np.mean(dca_vals)) if dca_vals else None,
            "dcc_hit_10a_rate": float(np.mean(dcc_vals)) if dcc_vals else None,
            "n_holo_evaluated": len(dca_vals),
            "median_runtime_sec": float(np.median(runtimes)),
            "mean_runtime_sec": float(np.mean(runtimes)),
        }

    def _agg_cluster_collapsed(subset: list[TargetEvalRecord]) -> dict[str, Any]:
        """Stratum-pure family-cluster-collapsed equal-weight aggregate (Protocol v3.5)."""
        scored = [r for r in subset if r.pr_auc is not None and r.auroc is not None]
        if not scored:
            return {
                "n_clusters": 0,
                "n_targets": 0,
                "multi_member_clusters": {},
                "mean_pr_auc": None,
                "mean_auroc": None,
                "mean_ef_5pct": None,
                "mean_ef_10pct": None,
                "mean_max_ji_top5": None,
                "top1_hit_rate": None,
                "top3_hit_rate": None,
                "top5_hit_rate": None,
                "top1_any_overlap_rate": None,
                "top3_any_overlap_rate": None,
                "top5_any_overlap_rate": None,
            }
        clusters: dict[str, list[TargetEvalRecord]] = {}
        for r in scored:
            base_cid = str(r.covariates.get("homolog_cluster") or r.target_id)
            cid = f"{base_cid}::{r.stratum}"
            clusters.setdefault(cid, []).append(r)

        def _cmean(fn: Any) -> float:
            vals = [float(np.mean([fn(r) for r in recs])) for recs in clusters.values()]
            return float(np.mean(vals))

        return {
            "n_clusters": len(clusters),
            "n_targets": len(scored),
            "multi_member_clusters": {cid: len(recs) for cid, recs in clusters.items() if len(recs) > 1},
            "mean_pr_auc": _cmean(lambda r: float(r.pr_auc)),
            "mean_auroc": _cmean(lambda r: float(r.auroc)),
            "mean_ef_5pct": _cmean(lambda r: float(r.ef_5pct or 0.0)),
            "mean_ef_10pct": _cmean(lambda r: float(r.ef_10pct or 0.0)),
            "mean_max_ji_top5": _cmean(lambda r: float(r.max_ji_top5 or 0.0)),
            "top1_hit_rate": _cmean(lambda r: 1.0 if r.top1_hit else 0.0),
            "top3_hit_rate": _cmean(lambda r: 1.0 if r.top3_hit else 0.0),
            "top5_hit_rate": _cmean(lambda r: 1.0 if r.top5_hit else 0.0),
            "top1_any_overlap_rate": _cmean(lambda r: 1.0 if r.top1_any_overlap else 0.0),
            "top3_any_overlap_rate": _cmean(lambda r: 1.0 if r.top3_any_overlap else 0.0),
            "top5_any_overlap_rate": _cmean(lambda r: 1.0 if r.top5_any_overlap else 0.0),
        }

    non_blind = [r for r in records if r.stratum not in ("blind", "rigid_negative")]
    preformed = [r for r in non_blind if r.stratum == "preformed"]
    cryptic = [r for r in non_blind if r.stratum == "cryptic"]
    by_archetype = {
        arch: _agg([r for r in non_blind if r.archetype == arch]) for arch in sorted({r.archetype for r in non_blind})
    }
    by_resolution_tier = {
        rt: _agg([r for r in non_blind if r.resolution_tier == rt])
        for rt in sorted({r.resolution_tier for r in non_blind})
    }

    n_failed_stall_total = sum(1 for r in records if r.status == "failed_stall")
    n_failed_ceiling_total = sum(1 for r in records if r.status == "failed_compute_ceiling")
    n_failed_crash_total = sum(1 for r in records if r.status in CRASH_FAILURE_STATUSES)
    n_failed_degenerate_total = sum(1 for r in records if r.status == "failed_degenerate")
    ok_non_blind = [r for r in non_blind if r.status == "ok"]

    # Aggregate paired Wilcoxon null_audit across N1, N2, N4 when evaluated.
    null_audit: dict[str, Any] = {}
    for n_key in ("N1_maslov_sneppen", "N2_distance_shell_shuffle", "N4_random_seed_patches"):
        obs_prs: list[float] = []
        null_prs: list[float] = []
        z_prs: list[float] = []
        obs_aus: list[float] = []
        null_aus: list[float] = []
        z_aus: list[float] = []
        for r in ok_non_blind:
            n_info = r.nulls.get(n_key) if isinstance(r.nulls, dict) else None
            if not isinstance(n_info, dict) or not n_info.get("evaluated"):
                continue
            if r.pr_auc is not None and n_info.get("mean_pr_auc") is not None:
                obs_prs.append(float(r.pr_auc))
                null_prs.append(float(n_info["mean_pr_auc"]))
                if n_info.get("z_pr_auc") is not None:
                    z_prs.append(float(n_info["z_pr_auc"]))
            if r.auroc is not None and n_info.get("mean_auroc") is not None:
                obs_aus.append(float(r.auroc))
                null_aus.append(float(n_info["mean_auroc"]))
                if n_info.get("z_auroc") is not None:
                    z_aus.append(float(n_info["z_auroc"]))
        if obs_prs:
            w_pr = paired_wilcoxon_signed_rank(obs_prs, null_prs)["p_one_sided_greater"] if len(obs_prs) >= 2 else None
            w_au = paired_wilcoxon_signed_rank(obs_aus, null_aus)["p_one_sided_greater"] if len(obs_aus) >= 2 else None
            null_audit[n_key] = {
                "n_targets_evaluated": len(obs_prs),
                "mean_obs_pr_auc": float(np.mean(obs_prs)),
                "mean_null_pr_auc": float(np.mean(null_prs)),
                "mean_delta_pr_auc": float(np.mean(np.asarray(obs_prs) - np.asarray(null_prs))),
                "median_z_pr_auc": float(np.median(z_prs)) if z_prs else None,
                "wilcoxon_pr_auc_p_greater": float(w_pr) if w_pr is not None else None,
                "mean_obs_auroc": float(np.mean(obs_aus)) if obs_aus else None,
                "mean_null_auroc": float(np.mean(null_aus)) if null_aus else None,
                "mean_delta_auroc": (float(np.mean(np.asarray(obs_aus) - np.asarray(null_aus))) if obs_aus else None),
                "median_z_auroc": float(np.median(z_aus)) if z_aus else None,
                "wilcoxon_auroc_p_greater": float(w_au) if w_au is not None else None,
            }

    aggregate = {
        "overall": _agg(non_blind),
        "completed_subset_diagnostic": _agg(ok_non_blind),
        "cluster_collapsed": _agg_cluster_collapsed(non_blind),
        "preformed": _agg(preformed),
        "cryptic": _agg(cryptic),
        "by_archetype": by_archetype,
        "by_resolution_tier": by_resolution_tier,
        "null_audit": null_audit,
        "n_failed": sum(1 for r in records if r.status in FAILED_STATUSES),
        "n_timeout": sum(1 for r in records if r.status in TIMEOUT_FAILURE_STATUSES),
        "n_failed_stall": n_failed_stall_total,
        "n_failed_compute_ceiling": n_failed_ceiling_total,
        "n_failed_crash": n_failed_crash_total,
        "n_failed_degenerate": n_failed_degenerate_total,
        "n_blind": sum(1 for r in records if r.stratum in ("blind", "rigid_negative")),
        "median_runtime_sec": float(np.median([r.runtime_sec for r in records])) if records else 0.0,
        "mean_runtime_sec": float(np.mean([r.runtime_sec for r in records])) if records else 0.0,
    }

    covariate_breakdowns: dict[str, Any] = {
        "by_archetype": by_archetype,
        "by_resolution_tier": by_resolution_tier,
        "assembly_truncated": {
            "true": _agg([r for r in non_blind if r.covariates.get("assembly_truncated") is True]),
            "false": _agg([r for r in non_blind if r.covariates.get("assembly_truncated") is False]),
        },
        "stripped_metal_or_cofactor": {
            "true": _agg([r for r in non_blind if r.covariates.get("stripped_metal_or_cofactor") is True]),
            "false": _agg([r for r in non_blind if r.covariates.get("stripped_metal_or_cofactor") is False]),
        },
        "has_organic_cosolvent_in_pocket": {
            "true": _agg([r for r in non_blind if r.covariates.get("has_organic_cosolvent_in_pocket") is True]),
            "false": _agg([r for r in non_blind if r.covariates.get("has_organic_cosolvent_in_pocket") is False]),
        },
    }

    # Dynamic multi-member homolog_cluster breakdowns (never hardcodes dataset-specific cluster IDs).
    cluster_counts = Counter(
        str(r.covariates.get("homolog_cluster")) for r in non_blind if r.covariates.get("homolog_cluster")
    )
    multi_member_breakdowns: dict[str, Any] = {}
    for cid in sorted(c for c, cnt in cluster_counts.items() if cnt >= 2):
        entry_bd = {
            "in_cluster": _agg([r for r in non_blind if r.covariates.get("homolog_cluster") == cid]),
            "outside_cluster": _agg([r for r in non_blind if r.covariates.get("homolog_cluster") != cid]),
        }
        multi_member_breakdowns[cid] = entry_bd
        covariate_breakdowns[cid] = entry_bd
    covariate_breakdowns["multi_member_homolog_clusters"] = multi_member_breakdowns

    return aggregate, covariate_breakdowns


def evaluate_solver(
    solver: AllostericSolver,
    *,
    tier: BenchmarkTier = "tier1_dev",
    mode: Literal["fast", "full"] = "fast",
    beta: float = 0.5,
    seed: int = 42,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_null_graph_replicates: int = 25,
    n_null_seed_replicates: int = 10,
    target_ids: Sequence[str] | None = None,
    save_connectivity_dir: str | Path | None = None,
    verify_invariance: bool = False,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    solver_spec: str = "",
    solver_sha256: str = "",
    output_path: str | Path | None = None,
) -> EvaluationRunReport:
    """Evaluate an ``AllostericSolver`` blindly on a locked benchmark tier (Protocol v3.5).

    Optionally restricts evaluation to an explicit non-empty ``target_ids`` subset
    (validated strictly against the locked manifest) while preserving exact full-tier
    ``manifest_sha256`` provenance and invariance verification.
    """
    if mode not in ("fast", "full"):
        raise ValueError(f"Invalid mode '{mode}'. Expected 'fast' or 'full'.")
    min_null_reps = 1 if mode == "full" else 0
    n_null_graph_replicates = _validate_strict_int(
        n_null_graph_replicates, "n_null_graph_replicates", min_value=min_null_reps
    )
    n_null_seed_replicates = _validate_strict_int(
        n_null_seed_replicates, "n_null_seed_replicates", min_value=min_null_reps
    )

    _enforce_holdout_guard(
        tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )

    if not isinstance(solver, AllostericSolver):
        raise TypeError("solver must implement evalpipe.contract.AllostericSolver")
    metadata = SolverMetadata.model_validate(solver.metadata)

    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    conn_dir: Path | None = None
    if save_connectivity_dir is not None:
        conn_dir = Path(save_connectivity_dir)
        if not conn_dir.is_absolute():
            conn_dir = root / conn_dir

    manifest, manifest_sha, manifest_hashes = _load_and_verify_tier_manifest(root, tier)
    entries_by_id = {e.target_id: e for e in manifest.entries}
    selected_ids = validate_target_ids_selection(
        [e.target_id for e in manifest.entries],
        target_ids,
        label=f"target_ids for tier '{tier}'",
    )
    selected_entries = [entries_by_id[tid] for tid in selected_ids]
    git_sha, git_dirty = _git_provenance(root)

    records: list[TargetEvalRecord] = []
    invariance_checks: list[dict[str, Any]] = []
    checked_monomer = False
    checked_oligomer = False
    checked_assembly = False

    for entry in selected_entries:
        cif_path = root / entry.apo_cif_path
        min_seq, max_seq = entry_seq_bounds(entry)
        structure, raw_atoms = load_and_clean_structure_with_atoms(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        graph = build_structural_graph(structure, beta=beta)

        # Runtime seed stripping: blind unseeded solvers physically cannot see orthosteric_residues.
        effective_ortho = list(entry.orthosteric_residues) if metadata.uses_orthosteric_seed else []
        solver_out: SolverOutput | None = None
        err_msg: str | None = None
        fail_status: TargetFailureStatus = "failed_crash"
        t0 = time.perf_counter()
        try:
            raw_out = run_solver_with_watchdog(
                solver,
                structure,
                graph,
                effective_ortho,
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
            )
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            solver_out = SolverOutput.model_validate(raw_out)
        except SolverStallError as exc:
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            err_msg = f"Stall ({stall_timeout_sec:.1f}s): {exc}"
            fail_status = "failed_stall"
        except (SolverComputeCeilingError, TimeoutError, subprocess.TimeoutExpired) as exc:
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            err_msg = f"Compute ceiling ({timeout_sec:.1f}s): {exc}"
            fail_status = "failed_compute_ceiling"
        except Exception as exc:
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            err_msg = f"{type(exc).__name__}: {exc}"
            fail_status = "failed_crash"

        rec = _evaluate_single_target(
            entry,
            structure,
            graph,
            solver_out,
            error_message=err_msg,
            failure_status=fail_status,
            elapsed_runtime_sec=elapsed_sec,
            mode=mode,
            seed=seed,
            base_dir=root,
            solver=solver,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            n_null_graph_replicates=n_null_graph_replicates,
            n_null_seed_replicates=n_null_seed_replicates,
            save_connectivity_dir=conn_dir,
            raw_atoms=raw_atoms,
        )
        records.append(rec)

        # Protocol v3.5: Verify SE(3)+permutation invariance on a monomer,
        # multi-chain oligomer, AND biological assembly (_asm1.cif) when present.
        if (
            verify_invariance
            and entry.stratum not in ("blind", "rigid_negative")
            and solver_out is not None
            and rec.status == "ok"
        ):
            is_assembly = ("_asm" in entry.apo_cif_path.lower()) or any("-" in c for c in structure.chains)
            is_oligo = len(structure.chains) > 1
            should_check = (
                (not is_oligo and not checked_monomer)
                or (is_oligo and not is_assembly and not checked_oligomer)
                or (is_assembly and not checked_assembly)
            )
            if should_check:
                orig_scores, orig_cmat = align_solver_output(structure, solver_out)
                orig_blocks = align_block_assignments(structure, solver_out)
                chk = run_se3_permutation_invariance_check(
                    solver,
                    structure,
                    graph,
                    entry,
                    orig_scores,
                    orig_cmat=orig_cmat,
                    orig_block_assignments=orig_blocks,
                    seed=seed,
                    n_rotations=2,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                )
                invariance_checks.append(chk)
                if is_assembly:
                    checked_assembly = True
                    if not is_oligo:
                        checked_monomer = True
                elif is_oligo:
                    checked_oligomer = True
                else:
                    checked_monomer = True

    invariance_check: dict[str, Any] | None = None
    if verify_invariance:
        if invariance_checks:
            valid_drifts = [
                float(c["max_abs_score_drift"]) for c in invariance_checks if c.get("max_abs_score_drift") is not None
            ]
            valid_cmat_drifts = [
                float(c["max_abs_cmat_drift"]) for c in invariance_checks if c.get("max_abs_cmat_drift") is not None
            ]
            all_passed = all(bool(c.get("passed")) for c in invariance_checks)
            errors = [c["error"] for c in invariance_checks if c.get("error")]
            invariance_check = {
                "target_id": invariance_checks[0]["target_id"],
                "targets_checked": [c["target_id"] for c in invariance_checks],
                "invariance_mode": metadata.invariance_mode,
                "per_target": invariance_checks,
                "max_abs_score_drift": max(valid_drifts) if valid_drifts else None,
                "max_abs_cmat_drift": max(valid_cmat_drifts) if valid_cmat_drifts else None,
                "cmat_checked": any(bool(c.get("cmat_checked")) for c in invariance_checks),
                "passed": all_passed,
                "error": errors[0] if errors else None,
            }
        else:
            invariance_check = {
                "target_id": None,
                "targets_checked": [],
                "invariance_mode": metadata.invariance_mode,
                "per_target": [],
                "max_abs_score_drift": None,
                "max_abs_cmat_drift": None,
                "cmat_checked": False,
                "passed": False,
                "error": "No passing targets available for invariance check",
            }

    aggregate_summary, covariate_breakdowns = _summarize_records(records)
    report = EvaluationRunReport(
        harness_version=HARNESS_VERSION,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit_sha=git_sha,
        git_dirty=git_dirty,
        tier=tier,
        eval_mode=mode,
        nulls_mode="live_full" if mode == "full" else "not_run",
        beta=float(beta),
        seed=int(seed),
        timeout_sec=float(timeout_sec),
        stall_timeout_sec=float(stall_timeout_sec),
        manifest_sha256=manifest_sha,
        manifest_hashes=manifest_hashes,
        solver_spec=solver_spec,
        solver_sha256=solver_sha256,
        solver_metadata=metadata,
        n_targets_total=len(records),
        n_evaluated=sum(1 for r in records if r.status == "ok"),
        n_blind=sum(1 for r in records if r.status == "blind_predicted"),
        n_failed=sum(1 for r in records if r.status in FAILED_STATUSES),
        invariance_check=invariance_check,
        aggregate_summary=aggregate_summary,
        covariate_breakdowns=covariate_breakdowns,
        records=records,
    )

    if output_path is not None:
        out = Path(output_path)
        if not out.is_absolute():
            out = root / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return report


__all__ = [
    "HARNESS_VERSION",
    "MANIFEST_REL_PATHS",
    "evaluate_solver",
    "load_solver",
    "run_se3_permutation_invariance_check",
    "verify_premeasurement_artifact_invariance",
    "verify_stage2_hardware_invariance",
]
