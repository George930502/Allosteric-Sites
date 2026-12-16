"""Size-invariant, seed-honest specificity calibration on positive and rigid-negative cohorts.

Implements Protocol v3.4 within-protein spatial null-Z calibration (``Z_spatial``) and
co-primary ``log(N_surf)``-residualized separation AUROC (``size_residualized_sep_auroc``)
on ``tier1_dev`` + ``aux_rigid_negatives``.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from evalpipe import HARNESS_VERSION
from evalpipe.contract import (
    AllostericSolver,
    BenchmarkTier,
    SolverMetadata,
    SolverOutput,
    SpecificityReport,
    SpecificityTargetRecord,
    TargetFailureStatus,
)
from evalpipe.controls import build_surface_adjacency, grow_bfs_patch_deterministic
from evalpipe.hygiene import CleanedStructure, build_structural_graph, load_and_clean_structure
from evalpipe.metrics import compute_auroc, evaluate_top5_hits
from evalpipe.models import BenchmarkEntry
from evalpipe.projection import build_surface_and_distal_mask, project_cleaned_structure
from evalpipe.runner import (
    _align_solver_output,
    _default_repo_root,
    _enforce_holdout_guard,
    _entry_seq_bounds,
    _git_provenance,
    _load_and_verify_tier_manifest,
)
from evalpipe.watchdog import (
    DEFAULT_STALL_TIMEOUT_SEC,
    DEFAULT_TIMEOUT_SEC,
    SolverComputeCeilingError,
    SolverStallError,
    run_solver_with_watchdog,
)


def canonical_pseudo_orthosteric_patch(
    structure: CleanedStructure,
    *,
    patch_size: int = 12,
    contact_cutoff_A: float = 8.0,
) -> list[str]:
    """Build a deterministic canonical contiguous BFS surface patch for pseudo-seed diagnostics.

    Selects eligible surface residues (``rsasa >= 0.05 | ca_neighbors_10a <= p90``),
    orders them canonically by residue key, chooses the canonical median-burial
    surface residue as seed (tie-breaking by canonical residue key), and grows a
    deterministic contiguous BFS patch of size ``min(patch_size, n_surface)``.
    Strictly SE(3)- and residue-order-permutation-invariant.
    """
    n = len(structure.residues)
    if n == 0:
        return []
    _, surface_mask, _ = build_surface_and_distal_mask(
        structure.ca_coords,
        structure.heavy_atoms_by_idx,
        structure.rsasa_array,
        structure.ca_neighbors_10a_array,
        ortho_indices=(),
    )
    surf_idx = [i for i in range(n) if bool(surface_mask[i])]
    if not surf_idx:
        surf_idx = list(range(n))
    surf_sorted = sorted(surf_idx, key=lambda i: str(structure.residues[i].key))
    surf_arr = np.asarray(surf_sorted, dtype=int)
    surf_burial = np.asarray(structure.ca_neighbors_10a_array[surf_arr], dtype=np.float64)
    med_burial = float(np.median(surf_burial))
    seed_local = min(
        range(surf_arr.size),
        key=lambda u: (abs(float(surf_burial[u]) - med_burial), str(structure.residues[int(surf_arr[u])].key)),
    )
    adj, sub_dmat = build_surface_adjacency(
        surf_arr, structure.ca_dmat, contact_cutoff_A=contact_cutoff_A
    )
    local_patch = grow_bfs_patch_deterministic(
        seed_local,
        min(max(1, int(patch_size)), surf_arr.size),
        adj,
        sub_dmat,
    )
    global_patch = sorted(
        (int(surf_arr[u]) for u in local_patch),
        key=lambda i: str(structure.residues[i].key),
    )
    return [structure.residues[i].key for i in global_patch]


def compute_within_protein_spatial_null_z(
    structure: CleanedStructure,
    aligned_scores: np.ndarray,
    ortho_keys: list[str],
    *,
    exclude_keys: Sequence[str] | set[str] = (),
    seed: int,
    target_id: str,
    n_permutations: int = 50,
) -> tuple[float, float, float, float, int, list[Any]]:
    """Compute observed Top-1 site score and Within-Protein Spatial Null-Z (Protocol v3.4).

    Permutes ``aligned_scores`` across distal (non-orthosteric, non-secondary) residues
    ``R = n_permutations`` times deterministically (seeded by ``(seed, target_id)``),
    projects each permutation through ``project_cleaned_structure`` on the identical
    protein structure, and returns ``(top1_obs, z_spatial, perm_mean, perm_sd, n_surf_eligible, obs_sites)``.
    """
    proj_obs = project_cleaned_structure(
        structure,
        aligned_scores,
        ortho_keys=ortho_keys,
        exclude_keys=exclude_keys,
    )
    top1_obs = float(proj_obs.sites[0].score) if proj_obs.sites else 0.0
    if not math.isfinite(top1_obs):
        top1_obs = 0.0
    n_surf = int(proj_obs.n_surface_eligible)

    dmask = np.asarray(proj_obs.distal_mask, dtype=bool)
    distal_idx = np.flatnonzero(dmask)
    n_perm = max(2, int(n_permutations))
    if distal_idx.size < 3 or float(np.ptp(aligned_scores[distal_idx])) <= 1e-12:
        return top1_obs, 0.0, top1_obs, 0.0, n_surf, proj_obs.sites

    digest = hashlib.sha256(f"{seed}:{target_id}".encode()).digest()
    target_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(target_seed)

    perm_top1 = np.empty(n_perm, dtype=np.float64)
    base_distal = aligned_scores[distal_idx].copy()
    for r in range(n_perm):
        s_perm = aligned_scores.copy()
        s_perm[distal_idx] = rng.permutation(base_distal)
        proj_r = project_cleaned_structure(
            structure,
            s_perm,
            ortho_keys=ortho_keys,
            exclude_keys=exclude_keys,
        )
        s_top1 = float(proj_r.sites[0].score) if proj_r.sites else 0.0
        perm_top1[r] = s_top1 if math.isfinite(s_top1) else 0.0

    perm_mean = float(np.mean(perm_top1))
    perm_sd = float(np.std(perm_top1, ddof=1)) if n_perm > 1 else 0.0
    diff = top1_obs - perm_mean
    if perm_sd > 1e-12:
        z_spatial = float(diff / perm_sd)
    elif abs(diff) > 1e-12:
        z_spatial = float(math.copysign(math.sqrt(float(n_perm)), diff))
    else:
        z_spatial = 0.0
    if not math.isfinite(z_spatial):
        z_spatial = 0.0
    return top1_obs, z_spatial, perm_mean, perm_sd, n_surf, proj_obs.sites


def compute_specificity_summary(
    pos_records: list[SpecificityTargetRecord],
    neg_records: list[SpecificityTargetRecord],
) -> tuple[dict[str, Any], list[SpecificityTargetRecord], list[SpecificityTargetRecord]]:
    """Compute fixed-denominator specificity metrics with size-residualized ``Z_spatial`` (non-mutating).

    Regresses ``Z_spatial ~ 1 + log(N_surf)`` across positives + negatives and returns
    ``(summary_dict, updated_pos_records, updated_neg_records)`` without mutating the
    caller's input record objects in place.
    """
    if not pos_records or not neg_records:
        empty_summary = {
            "z_spatial_sep_auroc": None,
            "size_residualized_sep_auroc": None,
            "raw_top1_size_residualized_sep_auroc": None,
            "raw_top1_sep_auroc_confounded_diagnostic": None,
            "adaptive_z_threshold": None,
            "adaptive_threshold_source": None,
            "adaptive_far": None,
            "n_false_alarms": None,
            "adaptive_z_resid_threshold": None,
            "adaptive_far_size_residualized": None,
            "n_false_alarms_size_residualized": None,
            "size_ols_slope_log_nsurf": None,
            "size_ols_r_squared": None,
            "z_spatial_size_ols_slope_log_nsurf": None,
            "z_spatial_size_ols_r_squared": None,
        }
        return (
            empty_summary,
            [r.model_copy() for r in pos_records],
            [r.model_copy() for r in neg_records],
        )

    n_pos = len(pos_records)
    all_recs = pos_records + neg_records
    labels = np.asarray([1] * n_pos + [0] * len(neg_records), dtype=np.int8)
    z_all = np.asarray([float(r.z_spatial) for r in all_recs], dtype=np.float64)
    raw_all = np.asarray([float(r.top1_score) for r in all_recs], dtype=np.float64)
    log_nsurf = np.log(
        np.maximum(np.asarray([float(r.n_surface_eligible) for r in all_recs], dtype=np.float64), 2.0)
    )

    z_sep_auroc = compute_auroc(z_all, labels)
    raw_sep_auroc = compute_auroc(raw_all, labels)

    # Co-primary: log(N_surf)-residualized Z_spatial via OLS Z_spatial ~ 1 + log(N_surf).
    x_mat = np.column_stack([np.ones(len(all_recs), dtype=np.float64), log_nsurf])
    beta_z, _, _, _ = np.linalg.lstsq(x_mat, z_all, rcond=None)
    z_slope = float(beta_z[1]) if math.isfinite(float(beta_z[1])) else 0.0
    z_residuals = z_all - (x_mat @ beta_z)
    z_rss = float(np.sum(z_residuals**2))
    z_tss = float(np.sum((z_all - float(np.mean(z_all))) ** 2))
    z_r_squared = float(np.clip(1.0 - z_rss / z_tss, 0.0, 1.0)) if z_tss > 1e-15 else 0.0
    z_size_resid_auroc = compute_auroc(z_residuals, labels)

    updated_all = [
        rec.model_copy(
            update={
                "z_spatial_size_residualized": float(z_res) if math.isfinite(float(z_res)) else 0.0
            }
        )
        for rec, z_res in zip(all_recs, z_residuals.tolist(), strict=True)
    ]
    updated_pos = updated_all[:n_pos]
    updated_neg = updated_all[n_pos:]

    # Diagnostic: log(N_surf)-residualized raw Top1_score via OLS Top1_score ~ 1 + log(N_surf).
    beta_raw, _, _, _ = np.linalg.lstsq(x_mat, raw_all, rcond=None)
    raw_slope = float(beta_raw[1]) if math.isfinite(float(beta_raw[1])) else 0.0
    raw_residuals = raw_all - (x_mat @ beta_raw)
    raw_rss = float(np.sum(raw_residuals**2))
    raw_tss = float(np.sum((raw_all - float(np.mean(raw_all))) ** 2))
    raw_r_squared = float(np.clip(1.0 - raw_rss / raw_tss, 0.0, 1.0)) if raw_tss > 1e-15 else 0.0
    raw_size_resid_auroc = compute_auroc(raw_residuals, labels)

    # Adaptive FAR calibrated on Z_spatial using consistent top5_hit (JI >= 0.25).
    pos_hit_z = [float(r.z_spatial) for r in updated_pos if r.top5_hit is True]
    if pos_hit_z:
        adaptive_thr = float(np.median(pos_hit_z))
        thr_source = "positive_median_top5_hit_z_spatial"
    else:
        adaptive_thr = float(np.median([float(r.z_spatial) for r in updated_pos]))
        thr_source = "positive_median_all_z_spatial_fallback"

    n_false_alarms = sum(1 for r in updated_neg if float(r.z_spatial) > adaptive_thr)
    adaptive_far = float(n_false_alarms) / float(len(updated_neg))

    pos_hit_z_res = [
        float(r.z_spatial_size_residualized or 0.0) for r in updated_pos if r.top5_hit is True
    ]
    if pos_hit_z_res:
        adaptive_z_res_thr = float(np.median(pos_hit_z_res))
    else:
        adaptive_z_res_thr = float(
            np.median([float(r.z_spatial_size_residualized or 0.0) for r in updated_pos])
        )
    n_false_alarms_z_res = sum(
        1 for r in updated_neg if float(r.z_spatial_size_residualized or 0.0) > adaptive_z_res_thr
    )
    adaptive_far_z_res = float(n_false_alarms_z_res) / float(len(updated_neg))

    summary = {
        "z_spatial_sep_auroc": float(z_sep_auroc),
        "size_residualized_sep_auroc": float(z_size_resid_auroc),
        "raw_top1_size_residualized_sep_auroc": float(raw_size_resid_auroc),
        "raw_top1_sep_auroc_confounded_diagnostic": float(raw_sep_auroc),
        "adaptive_z_threshold": adaptive_thr,
        "adaptive_threshold_source": thr_source,
        "adaptive_far": adaptive_far,
        "n_false_alarms": int(n_false_alarms),
        "adaptive_z_resid_threshold": adaptive_z_res_thr,
        "adaptive_far_size_residualized": adaptive_far_z_res,
        "n_false_alarms_size_residualized": int(n_false_alarms_z_res),
        "size_ols_slope_log_nsurf": raw_slope,
        "size_ols_r_squared": raw_r_squared,
        "z_spatial_size_ols_slope_log_nsurf": z_slope,
        "z_spatial_size_ols_r_squared": z_r_squared,
    }
    return summary, updated_pos, updated_neg


def _compute_specificity_summary(
    pos_records: list[SpecificityTargetRecord],
    neg_records: list[SpecificityTargetRecord],
) -> dict[str, Any]:
    """Backward-compatible wrapper returning only the specificity summary dict without mutating inputs."""
    summary, _, _ = compute_specificity_summary(pos_records, neg_records)
    return summary


_canonical_pseudo_orthosteric_patch = canonical_pseudo_orthosteric_patch
_compute_within_protein_spatial_null_z = compute_within_protein_spatial_null_z


def evaluate_specificity(
    solver: AllostericSolver,
    *,
    positive_tier: BenchmarkTier = "tier1_dev",
    negative_tier: BenchmarkTier = "aux_rigid_negatives",
    beta: float = 0.5,
    seed: int = 42,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_spatial_permutations: int = 50,
    pseudo_patch_size: int = 12,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    solver_spec: str = "",
    solver_sha256: str = "",
    output_path: str | Path | None = None,
) -> SpecificityReport:
    """Evaluate size-invariant, seed-honest specificity on positive + rigid-negative cohorts (Protocol v3.4).

    - **Unseeded solvers (``uses_orthosteric_seed=False``):** Evaluates all targets under
      uniform fixed denominators with blind runtime seed stripping (``orthosteric_keys=[]``),
      full ``secondary_mask`` chaining on positives, Within-Protein Spatial Null-Z
      (``Z_spatial`` over ``R=50`` deterministic spatial score permutations), co-primary
      ``size_residualized_sep_auroc`` on ``z_spatial_size_residualized``, and adaptive FAR.
    - **Seeded solvers (``uses_orthosteric_seed=True``):** NEVER invokes ``solver.solve``
      with empty ``orthosteric_keys = []``. Main specificity status is
      ``"not_applicable_seed_required"`` (N/A), with unmutated ``positive_records``,
      alongside a clearly separated secondary ``pseudo_seed_diagnostic`` using a
      deterministic canonical 12-residue contiguous BFS surface patch on each rigid negative.
    """
    _enforce_holdout_guard(
        positive_tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )
    _enforce_holdout_guard(
        negative_tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )
    if not isinstance(solver, AllostericSolver):
        raise TypeError("solver must implement evalpipe.contract.AllostericSolver")
    metadata = SolverMetadata.model_validate(solver.metadata)

    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    pos_manifest, pos_sha, _ = _load_and_verify_tier_manifest(root, positive_tier)
    neg_manifest, neg_sha, _ = _load_and_verify_tier_manifest(root, negative_tier)
    git_sha, git_dirty = _git_provenance(root)

    def _eval_cohort_entry(
        entry: BenchmarkEntry,
        cohort: Literal["positive", "rigid_negative"],
        ortho_override: list[str] | None = None,
        preloaded_structure: CleanedStructure | None = None,
    ) -> SpecificityTargetRecord:
        if preloaded_structure is not None:
            structure = preloaded_structure
        else:
            cif_path = root / entry.apo_cif_path
            min_seq, max_seq = _entry_seq_bounds(entry)
            structure = load_and_clean_structure(
                cif_path,
                chains=entry.apo_chains,
                min_seq=min_seq,
                max_seq=max_seq,
                fallback_resolution_A=entry.apo_resolution_A,
            )
        graph = build_structural_graph(structure, beta=beta)
        eval_ortho_keys = (
            list(ortho_override)
            if ortho_override is not None
            else list(entry.orthosteric_residues)
        )
        solver_ortho_keys = (
            list(eval_ortho_keys) if metadata.uses_orthosteric_seed else []
        )
        allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
        secondary_set = (
            (set(entry.known_secondary_allosteric_residues) - set(allo_keys))
            if cohort == "positive"
            else set()
        )
        secondary_keys = sorted(secondary_set)
        secondary_idx = [
            structure.key_to_idx[k] for k in secondary_keys if k in structure.key_to_idx
        ]
        ortho_idx = [
            structure.key_to_idx[k] for k in eval_ortho_keys if k in structure.key_to_idx
        ]
        distal_mask_arr, _, eligible_mask_arr = build_surface_and_distal_mask(
            structure.ca_coords,
            structure.heavy_atoms_by_idx,
            structure.rsasa_array,
            structure.ca_neighbors_10a_array,
            ortho_idx,
            exclude_indices=secondary_idx,
        )
        n_surf_default = int(np.sum(eligible_mask_arr))

        err_msg: str | None = None
        fail_status: TargetFailureStatus = "failed_crash"
        aligned_scores: np.ndarray | None = None
        t0 = time.perf_counter()
        try:
            raw_out = run_solver_with_watchdog(
                solver,
                structure,
                graph,
                solver_ortho_keys,
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
            )
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            validated = SolverOutput.model_validate(raw_out)
            if validated.runtime_sec > 0.0:
                elapsed_sec = float(validated.runtime_sec)
            aligned_scores, _ = _align_solver_output(structure, validated)
            d_scores = aligned_scores[distal_mask_arr]
            if (
                d_scores.size == 0
                or not bool(np.all(np.isfinite(d_scores)))
                or float(np.ptp(d_scores)) <= 1e-12
            ):
                err_msg = "Degenerate distal score vector (non-finite or distal ptp <= 1e-12)."
                fail_status = "failed_degenerate"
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

        if err_msg is not None or aligned_scores is None:
            return SpecificityTargetRecord(
                target_id=entry.target_id,
                cohort=cohort,
                tier=entry.tier,
                n_residues=len(structure.residues),
                n_surface_eligible=n_surf_default,
                status=fail_status,
                error_message=err_msg,
                runtime_sec=elapsed_sec,
                top1_score=0.0,
                z_spatial=0.0,
                perm_mean=0.0,
                perm_sd=0.0,
                n_spatial_permutations=int(n_spatial_permutations),
                top5_hit=False if cohort == "positive" else None,
                pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
            )

        top1_obs, z_sp, perm_mean, perm_sd, n_surf, obs_sites = (
            compute_within_protein_spatial_null_z(
                structure,
                aligned_scores,
                eval_ortho_keys,
                exclude_keys=secondary_keys,
                seed=seed,
                target_id=entry.target_id,
                n_permutations=n_spatial_permutations,
            )
        )
        top5_hit_val: bool | None = None
        if cohort == "positive":
            ca_by_key = {r.key: structure.ca_coords[i] for i, r in enumerate(structure.residues)}
            hits = evaluate_top5_hits(
                obs_sites,
                allo_keys,
                true_sites=entry.allosteric_sites,
                ca_coords_by_key=ca_by_key,
            )
            top5_hit_val = bool(hits["top5_hit"])

        return SpecificityTargetRecord(
            target_id=entry.target_id,
            cohort=cohort,
            tier=entry.tier,
            n_residues=len(structure.residues),
            n_surface_eligible=n_surf,
            status="ok",
            runtime_sec=elapsed_sec,
            top1_score=top1_obs,
            z_spatial=z_sp,
            perm_mean=perm_mean,
            perm_sd=perm_sd,
            n_spatial_permutations=int(n_spatial_permutations),
            top5_hit=top5_hit_val,
            pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
        )

    pos_entries = [
        e
        for e in pos_manifest.entries
        if e.stratum not in ("blind", "rigid_negative") and len(e.allosteric_residues) > 0
    ]
    pos_records = [_eval_cohort_entry(e, "positive") for e in pos_entries]
    n_pos_failed = sum(1 for r in pos_records if r.status != "ok")

    if metadata.uses_orthosteric_seed:
        # Seed-honest protocol: load each rigid negative ONCE, derive canonical BFS patch,
        # and reuse the preloaded structure without mutating top-level positive_records.
        pseudo_neg_records: list[SpecificityTargetRecord] = []
        for entry in neg_manifest.entries:
            cif_path = root / entry.apo_cif_path
            min_seq, max_seq = _entry_seq_bounds(entry)
            struct_neg = load_and_clean_structure(
                cif_path,
                chains=entry.apo_chains,
                min_seq=min_seq,
                max_seq=max_seq,
                fallback_resolution_A=entry.apo_resolution_A,
            )
            pseudo_keys = canonical_pseudo_orthosteric_patch(
                struct_neg, patch_size=pseudo_patch_size
            )
            pseudo_neg_records.append(
                _eval_cohort_entry(
                    entry,
                    "rigid_negative",
                    ortho_override=pseudo_keys,
                    preloaded_structure=struct_neg,
                )
            )

        pseudo_metrics, _, updated_pseudo_neg = compute_specificity_summary(
            pos_records, pseudo_neg_records
        )
        pseudo_diag: dict[str, Any] = {
            "protocol_role": "secondary_pseudo_seed_diagnostic",
            "pseudo_patch_size": int(pseudo_patch_size),
            "n_negative_total": len(updated_pseudo_neg),
            "n_negative_failed": sum(1 for r in updated_pseudo_neg if r.status != "ok"),
            **pseudo_metrics,
            "negative_records": [r.model_dump() for r in updated_pseudo_neg],
        }
        report = SpecificityReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit_sha=git_sha,
            git_dirty=git_dirty,
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            positive_manifest_sha256=pos_sha,
            negative_manifest_sha256=neg_sha,
            beta=float(beta),
            seed=int(seed),
            timeout_sec=float(timeout_sec),
            stall_timeout_sec=float(stall_timeout_sec),
            n_spatial_permutations=int(n_spatial_permutations),
            solver_spec=solver_spec,
            solver_sha256=solver_sha256,
            solver_metadata=metadata,
            status="not_applicable_seed_required",
            reason=(
                "Solver requires orthosteric_keys (uses_orthosteric_seed=True); "
                "aux_rigid_negatives has no orthosteric annotations. See pseudo_seed_diagnostic "
                "for secondary canonical-BFS-patch diagnostic."
            ),
            n_positive_total=len(pos_records),
            n_positive_failed=n_pos_failed,
            n_negative_total=len(neg_manifest.entries),
            n_negative_failed=0,
            positive_records=pos_records,
            negative_records=[],
            pseudo_seed_diagnostic=pseudo_diag,
        )
    else:
        neg_records = [
            _eval_cohort_entry(e, "rigid_negative", ortho_override=[])
            for e in neg_manifest.entries
        ]
        n_neg_failed = sum(1 for r in neg_records if r.status != "ok")
        metrics, updated_pos, updated_neg = compute_specificity_summary(pos_records, neg_records)
        report = SpecificityReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit_sha=git_sha,
            git_dirty=git_dirty,
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            positive_manifest_sha256=pos_sha,
            negative_manifest_sha256=neg_sha,
            beta=float(beta),
            seed=int(seed),
            timeout_sec=float(timeout_sec),
            stall_timeout_sec=float(stall_timeout_sec),
            n_spatial_permutations=int(n_spatial_permutations),
            solver_spec=solver_spec,
            solver_sha256=solver_sha256,
            solver_metadata=metadata,
            status="ok",
            reason=None,
            n_positive_total=len(updated_pos),
            n_positive_failed=n_pos_failed,
            n_negative_total=len(updated_neg),
            n_negative_failed=n_neg_failed,
            positive_records=updated_pos,
            negative_records=updated_neg,
            pseudo_seed_diagnostic=None,
            **metrics,
        )

    if output_path is not None:
        out = Path(output_path)
        if not out.is_absolute():
            out = root / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return report
