"""Unified multi-paradigm benchmark runner on tier1_dev (n=25) & aux_rigid_negatives (n=14).

Replaces the legacy per-paradigm baseline runners with a single registry-driven CLI
covering all active paradigms (``classical``, ``traditional_ml``, ``deep_learning``,
``hybrid``, and forward-compatible ``quantum`` via ``allostery.registry``).

Directory layout under ``--output-dir`` (default: gitignored ``outputs/runs``):
- ``<output-dir>/<paradigm>/runs/<solver>_tier1_<mode>.json``
- ``<output-dir>/<paradigm>/specificity/<solver>_specificity.json``
- ``<output-dir>/<paradigm>/specificity/<paradigm>_specificity.json``
- ``<output-dir>/<paradigm>/ablations/<paradigm>_r1_to_r3_ablation.json``
- ``<output-dir>/unified/`` (raw ``evalpipe compare`` & cross-paradigm outputs)

Compact distilled summaries (strictly ``<= 256,000`` bytes each) are written under
``--results-dir`` (default: ``experiments/results``):
- ``<paradigm>_tier1_summary.json``
- ``<paradigm>_tier1_comparisons.json``
- ``<paradigm>_tier1_ablations.json``
- ``deep_learning_tier1_leakage_comparisons.json``
- ``cross_paradigm_champions.json``

NEVER reads or evaluates ``tier2_holdout`` or ``tier3_challenge``.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from allostery._learned_shared import (
    get_leakage_clean_targets,
    get_strict_l0_clean_targets,
)
from allostery.classical import (
    CLASSICAL_DETRENDED_PAIRS,
    CLASSICAL_STANDARD_SOLVERS,
    CLASSICAL_TRACK_A_SOLVERS,
    CLASSICAL_TRACK_B_SOLVERS,
)
from allostery.registry import (
    PARADIGM_ALIASES,
    get_solver_class,
    list_solver_names,
    total_active_solvers,
)
from evalpipe import HARNESS_VERSION
from evalpipe.compare import compare_runs
from evalpipe.contract import (
    FAILED_STATUSES,
    EvaluationRunReport,
    SolverOutput,
    SpecificityReport,
    SpecificityTargetRecord,
    TargetFailureStatus,
)
from evalpipe.hygiene import (
    build_structural_graph,
    degrade_structure_to_r3,
    load_and_clean_structure,
    load_and_clean_structure_with_atoms,
)
from evalpipe.metrics import evaluate_top5_hits
from evalpipe.runner import (
    SolverComputeCeilingError,
    SolverStallError,
    _align_solver_output,
    _entry_seq_bounds,
    _evaluate_single_target,
    _git_provenance,
    _load_and_verify_tier_manifest,
    _run_se3_permutation_invariance_check,
    _summarize_records,
    evaluate_solver,
    load_solver,
    run_solver_with_watchdog,
)
from evalpipe.specificity import (
    canonical_pseudo_orthosteric_patch,
    compute_specificity_summary,
    compute_within_protein_spatial_null_z,
    evaluate_specificity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCKED_TIER: Literal["tier1_dev"] = "tier1_dev"
RIGID_NEG_TIER: Literal["aux_rigid_negatives"] = "aux_rigid_negatives"
PROTOCOL_VERSION = "3.4"
DATASET_VERSION = "1.2"
SCHEMA_VERSION = "2.1.0"
DEFAULT_SEED = 42
DEFAULT_BETA = 0.5
DEFAULT_TIMEOUT_SEC = 7200.0
DEFAULT_STALL_TIMEOUT_SEC = 300.0
DEFAULT_N_SPATIAL_PERMUTATIONS = 50
DEFAULT_PSEUDO_PATCH_SIZE = 12
MAX_EXPERIMENT_JSON_BYTES = 256_000

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "runs"
DEFAULT_RESULTS_DIR = REPO_ROOT / "experiments" / "results"

PARADIGM_CHOICES: tuple[str, ...] = (
    "classical",
    "traditional_ml",
    "deep_learning",
    "hybrid",
    "quantum",
    "all",
)
CORE_PARADIGMS: tuple[str, ...] = (
    "classical",
    "traditional_ml",
    "deep_learning",
    "hybrid",
)
STAGE_CHOICES: tuple[str, ...] = (
    "full",
    "specificity",
    "ablations",
    "compare",
    "distill",
    "all",
)
R3_FALLBACK_SOLVERS: frozenset[str] = frozenset(
    {
        "bond_to_bond_bagpype",
        "essa_prody",
        "ohm",
    }
)


def parse_token_list(values: list[str] | None) -> list[str] | None:
    """Parse space- and/or comma-separated CLI token lists while preserving order."""
    if not values:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        for tok in raw.split(","):
            cleaned = tok.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
    return out or None


def global_holm_family_size() -> int:
    """Return active non-control baseline family size dynamically from the registry."""
    return total_active_solvers(include_sanity=False)


def paradigm_dir_name(taxonomy_group: str) -> str:
    """Map a canonical taxonomy group to its uniform ``outputs/runs/<paradigm>`` directory name."""
    norm = PARADIGM_ALIASES.get(taxonomy_group.strip().lower(), taxonomy_group.strip().lower())
    if norm in ("classical", "sanity_control"):
        return "classical"
    if norm == "quantum_propagator":
        return "quantum"
    return norm


def solver_spec_string(solver_name: str) -> str:
    """Return the ``module:ClassName`` spec string for a registered solver."""
    cls = get_solver_class(solver_name)
    return f"{cls.__module__}:{cls.__name__}"


def solver_paradigm_dir(solver_name: str) -> str:
    """Resolve the canonical ``outputs/runs/<paradigm>`` directory for a solver name."""
    for group in ("classical", "sanity_control", "traditional_ml", "deep_learning", "hybrid", "quantum_propagator"):
        if solver_name in list_solver_names(group):
            return paradigm_dir_name(group)
    raise KeyError(f"Unknown solver {solver_name!r}; not registered in allostery.registry")


def solvers_for_paradigm(paradigm: str, *, include_sanity: bool = True) -> tuple[str, ...]:
    """Return registered solvers belonging to a CLI paradigm selection."""
    key = paradigm.strip().lower()
    if key == "all":
        names: list[str] = []
        if include_sanity:
            names.extend(list_solver_names("sanity_control"))
        for grp in ("classical", "traditional_ml", "deep_learning", "hybrid", "quantum_propagator"):
            names.extend(list_solver_names(grp))
        return tuple(names)
    if key == "classical":
        base = list(list_solver_names("sanity_control")) if include_sanity else []
        return tuple(base + list(list_solver_names("classical")))
    norm = PARADIGM_ALIASES.get(key)
    if norm is None:
        raise ValueError(f"Unknown paradigm {paradigm!r}; expected one of {PARADIGM_CHOICES}")
    return list_solver_names(norm)


def run_report_path(output_dir: Path, solver_name: str, mode: str = "full") -> Path:
    """Return canonical path ``<output_dir>/<paradigm>/runs/<solver>_tier1_<mode>.json``."""
    pdir = solver_paradigm_dir(solver_name)
    return output_dir / pdir / "runs" / f"{solver_name}_tier1_{mode}.json"


def specificity_report_path(output_dir: Path, solver_name: str) -> Path:
    """Return canonical path ``<output_dir>/<paradigm>/specificity/<solver>_specificity.json``."""
    pdir = solver_paradigm_dir(solver_name)
    return output_dir / pdir / "specificity" / f"{solver_name}_specificity.json"


def specificity_summary_path(output_dir: Path, paradigm: str) -> Path:
    """Return canonical path ``<output_dir>/<paradigm>/specificity/<paradigm>_specificity.json``."""
    pdir = paradigm_dir_name(paradigm)
    return output_dir / pdir / "specificity" / f"{pdir}_specificity.json"


def ablation_report_path(output_dir: Path, paradigm: str, kind: str = "r1_to_r3") -> Path:
    """Return canonical path ``<output_dir>/<paradigm>/ablations/<paradigm>_<kind>_ablation.json``."""
    pdir = paradigm_dir_name(paradigm)
    return output_dir / pdir / "ablations" / f"{pdir}_{kind}_ablation.json"


def unified_dir(output_dir: Path) -> Path:
    """Return canonical ``<output_dir>/unified`` directory for comparison outputs."""
    return output_dir / "unified"


def _git_commit_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _fmt_metric(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "   N/A"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _base_stamp(
    *,
    manifest_sha256: str,
    tier: str = LOCKED_TIER,
    eval_mode: str = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
) -> dict[str, Any]:
    """Build canonical Protocol v3.4 / v1.2 metadata header for runner and distilled JSONs."""
    return {
        "schema_version": SCHEMA_VERSION,
        "harness_version": HARNESS_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "dataset_version": DATASET_VERSION,
        "git_commit_sha": _git_commit_sha(),
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_tier": tier,
        "manifest_sha256": manifest_sha256,
        "eval_mode": eval_mode,
        "seed": int(seed),
        "beta": float(beta),
    }


def _extract_metrics(ov: dict[str, Any]) -> dict[str, Any]:
    def _r(val: Any) -> float | None:
        return round(float(val), 6) if val is not None else None

    return {
        "mean_pr_auc": _r(ov.get("mean_pr_auc")),
        "median_pr_auc": _r(ov.get("median_pr_auc")),
        "mean_auroc": _r(ov.get("mean_auroc")),
        "mean_max_ji_top5": _r(ov.get("mean_max_ji_top5")),
        "top1_hit_rate": _r(ov.get("top1_hit_rate")),
        "top5_hit_rate": _r(ov.get("top5_hit_rate")),
        "top5_any_overlap_rate": _r(ov.get("top5_any_overlap_rate")),
        "dca_hit_4a_rate": _r(ov.get("dca_hit_4a_rate")),
        "dcc_hit_10a_rate": _r(ov.get("dcc_hit_10a_rate")),
    }


def _extract_invariance_max_drift(inv: dict[str, Any] | None) -> float | None:
    """Read the canonical ``max_abs_score_drift`` key emitted by ``evalpipe.runner``."""
    if not isinstance(inv, dict):
        return None
    val = inv.get("max_abs_score_drift")
    return float(val) if val is not None else None


def detect_classical_leader(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    mode: str = "full",
) -> str:
    """Auto-detect the Track B Pure Classical #1 leader by mean PR-AUC.

    Checks ``classical_tier1_summary.json`` (supporting both top-level ``mean_pr_auc``
    and nested ``overall.mean_pr_auc``), then falls back to scanning raw reports under
    ``<output_dir>/classical/runs/*_tier1_<mode>.json`` with ``taxonomy_group == "classical"``.
    """
    summary_path = results_dir / "classical_tier1_summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            solvers_field = data.get("solvers", {})
            rows = (
                [{"solver_name": k, **v} for k, v in solvers_field.items()]
                if isinstance(solvers_field, dict)
                else list(solvers_field)
            )
            best_name: str | None = None
            best_pr = -1.0
            for row in rows:
                sname = str(row.get("solver_name", ""))
                tax = row.get("taxonomy_group") or (row.get("metadata") or {}).get("taxonomy_group")
                track = row.get("track") or (row.get("metadata") or {}).get("track")
                if (
                    track == "B"
                    and tax in {"classical", "classical_physics"}
                    and sname not in {"random_noise", "naive_proximity"}
                ):
                    pr = row.get("mean_pr_auc")
                    if pr is None and isinstance(row.get("overall"), dict):
                        pr = row["overall"].get("mean_pr_auc")
                    if pr is not None and float(pr) > best_pr:
                        best_pr = float(pr)
                        best_name = sname
            if best_name and run_report_path(output_dir, best_name, mode).exists():
                return best_name
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    classical_runs_dir = output_dir / "classical" / "runs"
    best_name = None
    best_pr = -1.0
    if classical_runs_dir.is_dir():
        for p in sorted(classical_runs_dir.glob(f"*_tier1_{mode}.json")):
            rep = EvaluationRunReport.model_validate_json(p.read_text(encoding="utf-8"))
            meta = rep.solver_metadata
            if (
                meta.track == "B"
                and meta.taxonomy_group == "classical"
                and not meta.uses_external_ml
                and meta.solver_name not in {"random_noise", "naive_proximity"}
            ):
                pr = rep.aggregate_summary.get("overall", {}).get("mean_pr_auc")
                if pr is not None and float(pr) > best_pr:
                    best_pr = float(pr)
                    best_name = meta.solver_name
    if best_name:
        return best_name
    raise FileNotFoundError(
        f"Could not detect Track B Pure Classical #1 leader in {classical_runs_dir} or {summary_path}"
    )


def _invoke_solver_safely(
    solver_obj: Any,
    structure: Any,
    graph: Any,
    ortho_keys: list[str],
    *,
    seed: int,
    timeout_sec: float,
    stall_timeout_sec: float,
) -> tuple[SolverOutput | None, str | None, TargetFailureStatus | None, float]:
    """Invoke ``run_solver_with_watchdog`` with exact ``evalpipe.runner`` exception mapping."""
    t0 = time.perf_counter()
    try:
        raw_out = run_solver_with_watchdog(
            solver_obj,
            structure,
            graph,
            ortho_keys,
            seed=seed,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
        )
        elapsed_sec = max(0.0, time.perf_counter() - t0)
        solver_out = SolverOutput.model_validate(raw_out)
        if solver_out.runtime_sec == 0.0:
            solver_out = solver_out.model_copy(update={"runtime_sec": elapsed_sec})
        return solver_out, None, None, elapsed_sec
    except SolverStallError as exc:
        elapsed_sec = max(0.0, time.perf_counter() - t0)
        return None, f"Stall ({stall_timeout_sec:.1f}s): {exc}", "failed_stall", elapsed_sec
    except (SolverComputeCeilingError, TimeoutError, subprocess.TimeoutExpired) as exc:
        elapsed_sec = max(0.0, time.perf_counter() - t0)
        return None, f"Compute ceiling ({timeout_sec:.1f}s): {exc}", "failed_compute_ceiling", elapsed_sec
    except Exception as exc:
        elapsed_sec = max(0.0, time.perf_counter() - t0)
        return None, f"{type(exc).__name__}: {exc}", "failed_crash", elapsed_sec


def _evaluate_solver_subset(
    solver_obj: Any,
    *,
    target_ids: list[str],
    tier: Literal["tier1_dev"] = LOCKED_TIER,
    mode: Literal["fast", "full"] = "full",
    beta: float = DEFAULT_BETA,
    seed: int = DEFAULT_SEED,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = True,
    base_dir: Path = REPO_ROOT,
    solver_spec: str = "",
    solver_sha256: str = "",
    output_path: Path | None = None,
) -> EvaluationRunReport:
    """Evaluate a solver on an explicit target-ID subset using exact ``evalpipe.runner`` mechanics."""
    manifest, manifest_sha, manifest_hashes = _load_and_verify_tier_manifest(base_dir, tier)
    entries_by_id = {e.target_id: e for e in manifest.entries}
    missing = [tid for tid in target_ids if tid not in entries_by_id]
    if missing:
        raise ValueError(f"Unknown target_id(s) for {tier}: {missing}")
    selected_entries = [entries_by_id[tid] for tid in target_ids]

    metadata = solver_obj.metadata
    git_sha, git_dirty = _git_provenance(base_dir)
    records = []
    invariance_checks: list[dict[str, Any]] = []
    checked_monomer = False
    checked_oligomer = False
    checked_assembly = False

    for entry in selected_entries:
        cif_path = base_dir / entry.apo_cif_path
        min_seq, max_seq = _entry_seq_bounds(entry)
        structure, raw_atoms = load_and_clean_structure_with_atoms(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        graph = build_structural_graph(structure, beta=beta)
        effective_ortho = list(entry.orthosteric_residues) if metadata.uses_orthosteric_seed else []

        solver_out, err_msg, fail_status, elapsed_sec = _invoke_solver_safely(
            solver_obj,
            structure,
            graph,
            effective_ortho,
            seed=seed,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
        )
        rec = _evaluate_single_target(
            entry,
            structure,
            graph,
            solver_out,
            error_message=err_msg,
            failure_status=fail_status or "failed_crash",
            elapsed_runtime_sec=elapsed_sec,
            mode=mode,
            seed=seed,
            base_dir=base_dir,
            solver=solver_obj,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            raw_atoms=raw_atoms,
        )
        records.append(rec)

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
                orig_scores, _ = _align_solver_output(structure, solver_out)
                chk = _run_se3_permutation_invariance_check(
                    solver_obj,
                    structure,
                    graph,
                    entry,
                    orig_scores,
                    seed=seed,
                    n_rotations=2,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                )
                invariance_checks.append(chk)
                if is_assembly:
                    checked_assembly = True
                elif is_oligo:
                    checked_oligomer = True
                else:
                    checked_monomer = True

    invariance_check: dict[str, Any] | None = None
    if verify_invariance:
        if invariance_checks:
            valid_drifts = [
                float(c["max_abs_score_drift"])
                for c in invariance_checks
                if c.get("max_abs_score_drift") is not None
            ]
            invariance_check = {
                "target_id": invariance_checks[0]["target_id"],
                "targets_checked": [c["target_id"] for c in invariance_checks],
                "per_target": invariance_checks,
                "max_abs_score_drift": max(valid_drifts) if valid_drifts else None,
                "passed": all(bool(c.get("passed")) for c in invariance_checks),
                "error": next((c["error"] for c in invariance_checks if c.get("error")), None),
            }
        else:
            invariance_check = {
                "target_id": None,
                "targets_checked": [],
                "per_target": [],
                "max_abs_score_drift": None,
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
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


def _evaluate_specificity_subset(
    solver_obj: Any,
    *,
    pos_target_ids: list[str] | None,
    neg_target_ids: list[str] | None,
    beta: float = DEFAULT_BETA,
    seed: int = DEFAULT_SEED,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_spatial_permutations: int = DEFAULT_N_SPATIAL_PERMUTATIONS,
    pseudo_patch_size: int = DEFAULT_PSEUDO_PATCH_SIZE,
    base_dir: Path = REPO_ROOT,
    solver_spec: str = "",
    solver_sha256: str = "",
    output_path: Path | None = None,
) -> SpecificityReport:
    """Evaluate specificity on an explicit positive/negative target subset."""
    pos_manifest, pos_sha, _ = _load_and_verify_tier_manifest(base_dir, LOCKED_TIER)
    neg_manifest, neg_sha, _ = _load_and_verify_tier_manifest(base_dir, RIGID_NEG_TIER)
    metadata = solver_obj.metadata
    git_sha, git_dirty = _git_provenance(base_dir)

    pos_entries = [
        e
        for e in pos_manifest.entries
        if e.stratum not in ("blind", "rigid_negative") and len(e.allosteric_residues) > 0
    ]
    if pos_target_ids is not None:
        pos_map = {e.target_id: e for e in pos_entries}
        missing_pos = [t for t in pos_target_ids if t not in pos_map]
        if missing_pos:
            raise ValueError(f"Unknown positive target_id(s): {missing_pos}")
        pos_entries = [pos_map[t] for t in pos_target_ids]

    neg_entries = list(neg_manifest.entries)
    if neg_target_ids is not None:
        neg_map = {e.target_id: e for e in neg_entries}
        missing_neg = [t for t in neg_target_ids if t not in neg_map]
        if missing_neg:
            raise ValueError(f"Unknown negative target_id(s): {missing_neg}")
        neg_entries = [neg_map[t] for t in neg_target_ids]

    def _eval_one(
        entry: Any,
        cohort: Literal["positive", "rigid_negative"],
        ortho_override: list[str] | None = None,
        preloaded_structure: Any = None,
    ) -> SpecificityTargetRecord:
        if preloaded_structure is not None:
            structure = preloaded_structure
        else:
            min_seq, max_seq = _entry_seq_bounds(entry)
            structure = load_and_clean_structure(
                base_dir / entry.apo_cif_path,
                chains=entry.apo_chains,
                min_seq=min_seq,
                max_seq=max_seq,
                fallback_resolution_A=entry.apo_resolution_A,
            )
        graph = build_structural_graph(structure, beta=beta)
        ortho_keys = list(ortho_override) if ortho_override is not None else list(entry.orthosteric_residues)
        effective_ortho = list(ortho_keys) if metadata.uses_orthosteric_seed else []
        allo_keys = list(entry.allosteric_residues) if cohort == "positive" else []

        solver_out, err_msg, fail_status, elapsed_sec = _invoke_solver_safely(
            solver_obj,
            structure,
            graph,
            effective_ortho,
            seed=seed,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
        )
        if solver_out is None or fail_status is not None:
            return SpecificityTargetRecord(
                target_id=entry.target_id,
                cohort=cohort,
                tier=entry.tier,
                n_residues=len(structure.residues),
                n_surface_eligible=0,
                status=fail_status or "failed_crash",
                error_message=err_msg,
                runtime_sec=elapsed_sec,
                n_spatial_permutations=int(n_spatial_permutations),
                pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
            )

        scores_arr, align_err = _align_solver_output(structure, solver_out)
        if scores_arr is None:
            return SpecificityTargetRecord(
                target_id=entry.target_id,
                cohort=cohort,
                tier=entry.tier,
                n_residues=len(structure.residues),
                n_surface_eligible=0,
                status="failed_invalid_output",
                error_message=align_err,
                runtime_sec=elapsed_sec,
                n_spatial_permutations=int(n_spatial_permutations),
                pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
            )

        eval_ortho_keys = list(ortho_override) if ortho_override is not None else list(entry.orthosteric_residues)
        secondary_keys = list(entry.known_secondary_allosteric_residues) if cohort == "positive" else []
        top1_obs, z_sp, perm_mean, perm_sd, n_surf, obs_sites = compute_within_protein_spatial_null_z(
            structure,
            scores_arr,
            eval_ortho_keys,
            exclude_keys=secondary_keys,
            seed=seed,
            target_id=entry.target_id,
            n_permutations=n_spatial_permutations,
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

    pos_records = [_eval_one(e, "positive") for e in pos_entries]
    n_pos_failed = sum(1 for r in pos_records if r.status != "ok")

    if metadata.uses_orthosteric_seed:
        pseudo_neg_records: list[SpecificityTargetRecord] = []
        for entry in neg_entries:
            min_seq, max_seq = _entry_seq_bounds(entry)
            struct_neg = load_and_clean_structure(
                base_dir / entry.apo_cif_path,
                chains=entry.apo_chains,
                min_seq=min_seq,
                max_seq=max_seq,
                fallback_resolution_A=entry.apo_resolution_A,
            )
            pseudo_keys = canonical_pseudo_orthosteric_patch(struct_neg, patch_size=pseudo_patch_size)
            pseudo_neg_records.append(
                _eval_one(entry, "rigid_negative", ortho_override=pseudo_keys, preloaded_structure=struct_neg)
            )
        pseudo_metrics, _, updated_pseudo_neg = compute_specificity_summary(pos_records, pseudo_neg_records)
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
            positive_tier=LOCKED_TIER,
            negative_tier=RIGID_NEG_TIER,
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
                "aux_rigid_negatives has no orthosteric annotations."
            ),
            n_positive_total=len(pos_records),
            n_positive_failed=n_pos_failed,
            n_negative_total=len(neg_entries),
            n_negative_failed=0,
            positive_records=pos_records,
            negative_records=[],
            pseudo_seed_diagnostic=pseudo_diag,
        )
    else:
        neg_records = [_eval_one(e, "rigid_negative", ortho_override=[]) for e in neg_entries]
        n_neg_failed = sum(1 for r in neg_records if r.status != "ok")
        metrics, updated_pos, updated_neg = compute_specificity_summary(pos_records, neg_records)
        report = SpecificityReport(
            harness_version=HARNESS_VERSION,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit_sha=git_sha,
            git_dirty=git_dirty,
            positive_tier=LOCKED_TIER,
            negative_tier=RIGID_NEG_TIER,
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
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


def run_full_evaluations(
    solver_names: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = True,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Run ``evalpipe`` evaluation across the selected solvers."""
    summaries: list[dict[str, Any]] = []
    for solver_name in solver_names:
        spec = solver_spec_string(solver_name)
        rep_path = run_report_path(output_dir, solver_name, mode)
        rep_path.parent.mkdir(parents=True, exist_ok=True)

        if skip_existing and rep_path.exists():
            rep = EvaluationRunReport.model_validate_json(rep_path.read_text(encoding="utf-8"))
            ov = rep.aggregate_summary.get("overall", {})
            inv = rep.invariance_check or {}
            summaries.append(
                {
                    "solver_name": solver_name,
                    "taxonomy_group": rep.solver_metadata.taxonomy_group,
                    "skipped": True,
                    "n_evaluated": rep.n_evaluated,
                    "n_failed": rep.n_failed,
                    "mean_pr_auc": ov.get("mean_pr_auc"),
                    "mean_auroc": ov.get("mean_auroc"),
                    "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
                    "invariance_passed": inv.get("passed"),
                    "invariance_max_drift": _extract_invariance_max_drift(inv),
                    "wall_sec": 0.0,
                }
            )
            print(
                f"[SKIP] {solver_name:28s} PR-AUC={_fmt_metric(ov.get('mean_pr_auc'))} "
                f"failed={rep.n_failed}",
                flush=True,
            )
            continue

        t0 = time.perf_counter()
        solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
        if target_ids is not None:
            rep = _evaluate_solver_subset(
                solver_obj,
                target_ids=target_ids,
                tier=LOCKED_TIER,
                mode=mode,
                beta=beta,
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
                verify_invariance=verify_invariance,
                base_dir=REPO_ROOT,
                solver_spec=spec,
                solver_sha256=solver_sha,
                output_path=rep_path,
            )
        else:
            rep = evaluate_solver(
                solver_obj,
                tier=LOCKED_TIER,
                mode=mode,
                beta=beta,
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
                verify_invariance=verify_invariance,
                base_dir=REPO_ROOT,
                solver_spec=spec,
                solver_sha256=solver_sha,
                output_path=rep_path,
            )
        wall = time.perf_counter() - t0
        ov = rep.aggregate_summary.get("overall", {})
        inv = rep.invariance_check or {}
        max_drift = _extract_invariance_max_drift(inv)
        summaries.append(
            {
                "solver_name": solver_name,
                "taxonomy_group": rep.solver_metadata.taxonomy_group,
                "skipped": False,
                "n_evaluated": rep.n_evaluated,
                "n_failed": rep.n_failed,
                "mean_pr_auc": ov.get("mean_pr_auc"),
                "mean_auroc": ov.get("mean_auroc"),
                "mean_max_ji_top5": ov.get("mean_max_ji_top5"),
                "invariance_passed": inv.get("passed"),
                "invariance_max_drift": max_drift,
                "wall_sec": round(wall, 2),
            }
        )
        print(
            f"[DONE] {solver_name:28s} PR-AUC={_fmt_metric(ov.get('mean_pr_auc'))} "
            f"AUROC={_fmt_metric(ov.get('mean_auroc'))} "
            f"inv={inv.get('passed')}({max_drift}) failed={rep.n_failed} ({wall:.1f}s)",
            flush=True,
        )
        del solver_obj
        gc.collect()
    return summaries


def run_specificity_stage(
    solver_names: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_ids: list[str] | None = None,
    neg_target_ids: list[str] | None = None,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    n_spatial_permutations: int = DEFAULT_N_SPATIAL_PERMUTATIONS,
    skip_existing: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run native ``evalpipe`` specificity calibration and write uniform ``adaptive_far`` summaries."""
    _, rn_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, RIGID_NEG_TIER)
    by_paradigm: dict[str, list[dict[str, Any]]] = {}

    for solver_name in solver_names:
        pdir = solver_paradigm_dir(solver_name)
        sp_path = specificity_report_path(output_dir, solver_name)
        sp_path.parent.mkdir(parents=True, exist_ok=True)
        spec = solver_spec_string(solver_name)

        t0 = time.perf_counter()
        if skip_existing and sp_path.exists():
            rep = SpecificityReport.model_validate_json(sp_path.read_text(encoding="utf-8"))
        else:
            solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
            if target_ids is not None or neg_target_ids is not None:
                rep = _evaluate_specificity_subset(
                    solver_obj,
                    pos_target_ids=target_ids,
                    neg_target_ids=neg_target_ids,
                    beta=beta,
                    seed=seed,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                    n_spatial_permutations=n_spatial_permutations,
                    base_dir=REPO_ROOT,
                    solver_spec=spec,
                    solver_sha256=solver_sha,
                    output_path=sp_path,
                )
            else:
                rep = evaluate_specificity(
                    solver_obj,
                    positive_tier=LOCKED_TIER,
                    negative_tier=RIGID_NEG_TIER,
                    beta=beta,
                    seed=seed,
                    timeout_sec=timeout_sec,
                    stall_timeout_sec=stall_timeout_sec,
                    n_spatial_permutations=n_spatial_permutations,
                    base_dir=REPO_ROOT,
                    solver_spec=spec,
                    solver_sha256=solver_sha,
                    output_path=sp_path,
                )
            del solver_obj
            gc.collect()
        wall_sec = time.perf_counter() - t0

        row = {
            "solver_name": solver_name,
            "taxonomy_group": rep.solver_metadata.taxonomy_group,
            "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
            "track": rep.solver_metadata.track,
            "uses_orthosteric_seed": rep.solver_metadata.uses_orthosteric_seed,
            "status": rep.status,
            "reason": rep.reason,
            "n_positive_total": rep.n_positive_total,
            "n_positive_failed": rep.n_positive_failed,
            "n_negative_total": rep.n_negative_total,
            "n_negative_failed": rep.n_negative_failed,
            "z_spatial_sep_auroc": rep.z_spatial_sep_auroc,
            "size_residualized_sep_auroc": rep.size_residualized_sep_auroc,
            "raw_top1_sep_auroc_confounded_diagnostic": rep.raw_top1_sep_auroc_confounded_diagnostic,
            "adaptive_z_threshold": rep.adaptive_z_threshold,
            "adaptive_threshold_source": rep.adaptive_threshold_source,
            "adaptive_far": rep.adaptive_far,
            "n_false_alarms": rep.n_false_alarms,
            "pseudo_seed_diagnostic": rep.pseudo_seed_diagnostic,
            "wall_sec": round(wall_sec, 2),
        }
        by_paradigm.setdefault(pdir, []).append(row)
        print(
            f"[SPEC] {solver_name:28s} status={rep.status:28s} "
            f"Z_spatial_AUROC={_fmt_metric(rep.z_spatial_sep_auroc)} "
            f"FAR={_fmt_metric(rep.adaptive_far)} ({wall_sec:.1f}s)",
            flush=True,
        )

    written: dict[str, dict[str, Any]] = {}
    for pdir, rows in by_paradigm.items():
        payload = {
            **_base_stamp(manifest_sha256=rn_sha, tier=RIGID_NEG_TIER, eval_mode="full", seed=seed, beta=beta),
            "positive_tier": LOCKED_TIER,
            "negative_tier": RIGID_NEG_TIER,
            "paradigm": pdir,
            "n_spatial_permutations": int(n_spatial_permutations),
            "solvers": rows,
        }
        out_path = specificity_summary_path(output_dir, pdir)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written[pdir] = payload
    return written


def run_r1_to_r3_ablations(
    solver_names: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, dict[str, Any]]:
    """Run synthetic ``R1 -> R3`` C-alpha degradation ablation uniformly across paradigms."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    entries = list(manifest.entries)
    if target_ids is not None:
        emap = {e.target_id: e for e in entries}
        missing = [t for t in target_ids if t not in emap]
        if missing:
            raise ValueError(f"Unknown target_id(s) for R1->R3 ablation: {missing}")
        entries = [emap[t] for t in target_ids]

    degraded: list[tuple[Any, Any, Any]] = []
    for entry in entries:
        min_seq, max_seq = _entry_seq_bounds(entry)
        struct_r1 = load_and_clean_structure(
            REPO_ROOT / entry.apo_cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        struct_r3 = degrade_structure_to_r3(struct_r1)
        graph_r3 = build_structural_graph(struct_r3, beta=beta)
        degraded.append((entry, struct_r3, graph_r3))

    by_paradigm: dict[str, list[dict[str, Any]]] = {}
    for solver_name in solver_names:
        pdir = solver_paradigm_dir(solver_name)
        spec = solver_spec_string(solver_name)
        solver_obj, _ = load_solver(spec, base_dir=REPO_ROOT)

        r1_ov: dict[str, Any] = {}
        r1_n_failed: int | None = None
        rp = run_report_path(output_dir, solver_name, mode)
        if rp.exists():
            r1_rep = EvaluationRunReport.model_validate_json(rp.read_text(encoding="utf-8"))
            r1_ov = r1_rep.aggregate_summary.get("overall", {})
            r1_n_failed = r1_rep.n_failed

        t0 = time.perf_counter()
        r3_records = []
        error_samples: list[str] = []
        for entry, struct_r3, graph_r3 in degraded:
            solver_out: SolverOutput | None = None
            err_msg: str | None = None
            ts = time.perf_counter()
            try:
                raw_out = solver_obj.solve(
                    struct_r3,
                    graph_r3,
                    list(entry.orthosteric_residues),
                    seed=seed,
                )
                solver_out = SolverOutput.model_validate(raw_out)
                if solver_out.runtime_sec == 0.0:
                    solver_out = solver_out.model_copy(
                        update={"runtime_sec": max(0.0, time.perf_counter() - ts)}
                    )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                if len(error_samples) < 2:
                    error_samples.append(f"{entry.target_id}: {err_msg}")

            rec = _evaluate_single_target(
                entry,
                struct_r3,
                graph_r3,
                solver_out,
                error_message=err_msg,
                mode="fast",
                seed=seed,
                base_dir=REPO_ROOT,
                solver=None,
                timeout_sec=timeout_sec,
            )
            r3_records.append(rec)

        r3_agg, _ = _summarize_records(r3_records)
        r3_ov = r3_agg["overall"]
        n_total = len(r3_records)
        n_failed = int(r3_agg["n_failed"])
        n_ok = n_total - n_failed
        wall_sec = time.perf_counter() - t0

        r1_pr = r1_ov.get("mean_pr_auc")
        r3_pr = r3_ov.get("mean_pr_auc")
        r1_au = r1_ov.get("mean_auroc")
        r3_au = r3_ov.get("mean_auroc")
        r1_ji = r1_ov.get("mean_max_ji_top5")
        r3_ji = r3_ov.get("mean_max_ji_top5")

        if n_failed == n_total:
            r3_compat = "incompatible"
        elif n_failed > 0:
            r3_compat = "partial"
        elif solver_name in R3_FALLBACK_SOLVERS:
            r3_compat = "fallback"
        else:
            r3_compat = "native"

        row = {
            "solver_name": solver_name,
            "taxonomy_group": solver_obj.metadata.taxonomy_group,
            "hybrid_subtype": solver_obj.metadata.hybrid_subtype,
            "track": solver_obj.metadata.track,
            "family": solver_obj.metadata.family,
            "r3_policy": solver_obj.metadata.r3_policy,
            "r3_compatibility": r3_compat,
            "n_targets_total": n_total,
            "r1_n_failed": r1_n_failed,
            "r3_n_ok": n_ok,
            "r3_n_failed": n_failed,
            "r3_failure_rate": round(n_failed / n_total, 4) if n_total else 0.0,
            "r1_mean_pr_auc": round(float(r1_pr), 6) if r1_pr is not None else None,
            "r3_mean_pr_auc": round(float(r3_pr), 6) if r3_pr is not None else None,
            "delta_pr_auc": (
                round(float(r3_pr - r1_pr), 6) if (r1_pr is not None and r3_pr is not None) else None
            ),
            "r1_mean_auroc": round(float(r1_au), 6) if r1_au is not None else None,
            "r3_mean_auroc": round(float(r3_au), 6) if r3_au is not None else None,
            "delta_auroc": (
                round(float(r3_au - r1_au), 6) if (r1_au is not None and r3_au is not None) else None
            ),
            "r1_mean_max_ji_top5": round(float(r1_ji), 6) if r1_ji is not None else None,
            "r3_mean_max_ji_top5": round(float(r3_ji), 6) if r3_ji is not None else None,
            "delta_max_ji_top5": (
                round(float(r3_ji - r1_ji), 6) if (r1_ji is not None and r3_ji is not None) else None
            ),
            "r3_preformed_pr_auc": (
                round(float(r3_agg["preformed"]["mean_pr_auc"]), 6)
                if r3_agg["preformed"].get("mean_pr_auc") is not None
                else None
            ),
            "r3_cryptic_pr_auc": (
                round(float(r3_agg["cryptic"]["mean_pr_auc"]), 6)
                if r3_agg["cryptic"].get("mean_pr_auc") is not None
                else None
            ),
            "wall_sec": round(wall_sec, 2),
            "error_samples": error_samples,
        }
        by_paradigm.setdefault(pdir, []).append(row)
        print(
            f"[R1->R3] {solver_name:28s} compat={r3_compat:12s} ok={n_ok:2d}/{n_total} "
            f"PR-AUC: {_fmt_metric(r1_pr)} -> {_fmt_metric(r3_pr)} ({wall_sec:.1f}s)",
            flush=True,
        )
        del solver_obj, r3_records
        gc.collect()

    written: dict[str, dict[str, Any]] = {}
    for pdir, rows in by_paradigm.items():
        payload = {
            **_base_stamp(manifest_sha256=manifest_sha, tier=LOCKED_TIER, eval_mode=mode, seed=seed, beta=beta),
            "paradigm": pdir,
            "ablation": "synthetic_r1_to_r3",
            "n_targets": len(degraded),
            "solvers": rows,
        }
        out_path = ablation_report_path(output_dir, pdir, "r1_to_r3")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written[pdir] = payload
    return written


def _compact_comparison_entry(c: dict[str, Any] | None) -> dict[str, Any] | None:
    """Distill a ``PairwiseComparisonResult`` dict to compact headline statistics."""
    if not isinstance(c, dict):
        return None
    nsg = c.get("neutral_superiority_gate") or {}
    pr_g = nsg.get("pr_auc_gate") or {}
    au_g = nsg.get("auroc_gate") or {}
    prev = nsg.get("prevalence_ols") or nsg.get("prevalence_neutrality") or {}

    def _r(val: Any) -> float | None:
        return round(float(val), 6) if val is not None else None

    return {
        "baseline_name": c.get("baseline_name"),
        "candidate_name": c.get("candidate_name"),
        "parity_status": c.get("parity_status"),
        "n_paired_targets": c.get("n_paired_targets"),
        "n_family_tests": c.get("n_family_tests"),
        "global_holm_family_size": c.get("global_holm_family_size"),
        "underpowered_subset_warning": c.get("underpowered_subset_warning"),
        "mean_pr_auc_baseline": _r(c.get("mean_pr_auc_baseline")),
        "mean_pr_auc_candidate": _r(c.get("mean_pr_auc_candidate")),
        "delta_pr_auc": _r(c.get("delta_pr_auc")),
        "mean_auroc_baseline": _r(c.get("mean_auroc_baseline")),
        "mean_auroc_candidate": _r(c.get("mean_auroc_candidate")),
        "delta_auroc": _r(c.get("delta_auroc")),
        "mean_max_ji_top5_baseline": _r(c.get("mean_max_ji_top5_baseline")),
        "mean_max_ji_top5_candidate": _r(c.get("mean_max_ji_top5_candidate")),
        "delta_max_ji_top5": _r(c.get("delta_max_ji_top5")),
        "verdict": c.get("verdict"),
        "pr_auc_gate": {
            "passed": pr_g.get("passed"),
            "p_holm": _r(pr_g.get("p_holm")),
            "p_holm_global": _r(pr_g.get("p_holm_global")),
            "p_one_sided_greater": _r((pr_g.get("wilcoxon") or {}).get("p_one_sided_greater")),
            "p_two_sided": _r((pr_g.get("wilcoxon") or {}).get("p_two_sided")),
            "r_rb": _r(pr_g.get("r_rb")),
            "bca_ci": [
                _r((pr_g.get("bca_ci") or {}).get("ci_low")),
                _r((pr_g.get("bca_ci") or {}).get("ci_high")),
            ],
            "ipw_mean_diff": _r(pr_g.get("ipw_mean_diff")),
        },
        "auroc_gate": {
            "passed": au_g.get("passed"),
            "p_holm": _r(au_g.get("p_holm")),
            "p_holm_global": _r(au_g.get("p_holm_global")),
            "p_one_sided_greater": _r((au_g.get("wilcoxon") or {}).get("p_one_sided_greater")),
            "p_two_sided": _r((au_g.get("wilcoxon") or {}).get("p_two_sided")),
            "r_rb": _r(au_g.get("r_rb")),
            "bca_ci": [
                _r((au_g.get("bca_ci") or {}).get("ci_low")),
                _r((au_g.get("bca_ci") or {}).get("ci_high")),
            ],
        },
        "prevalence_neutral_pass": prev.get("prevalence_neutral_pass"),
    }


def _compact_compare_report(rep: dict[str, Any]) -> dict[str, Any]:
    return {
        "baseline_solver": rep.get("baseline_solver"),
        "n_family_tests": len(rep.get("comparisons", [])),
        "comparisons": [_compact_comparison_entry(c) for c in rep.get("comparisons", [])],
    }


def _write_compact_json(path: Path, payload: dict[str, Any]) -> int:
    """Write JSON strictly under the ``256,000`` byte repository hygiene cap."""
    text = json.dumps(payload, indent=2) + "\n"
    size = len(text.encode("utf-8"))
    if size > MAX_EXPERIMENT_JSON_BYTES:
        text = json.dumps(payload, separators=(",", ":")) + "\n"
        size = len(text.encode("utf-8"))
    if size > MAX_EXPERIMENT_JSON_BYTES:
        raise ValueError(
            f"{path} exceeds {MAX_EXPERIMENT_JSON_BYTES:,} byte cap ({size:,} bytes)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return size


def run_comparisons_stage(
    paradigms: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    classical_leader: str | None = None,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
) -> dict[str, Any]:
    """Run ``evalpipe compare`` families under ``<output_dir>/unified/``."""
    _, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    udir = unified_dir(output_dir)
    udir.mkdir(parents=True, exist_ok=True)
    m_global = global_holm_family_size()
    out: dict[str, Any] = {
        **_base_stamp(manifest_sha256=manifest_sha, tier=LOCKED_TIER, eval_mode=mode, seed=seed, beta=beta),
        "global_holm_family_size": m_global,
        "paradigms": {},
    }

    leader_name: str | None = classical_leader
    if leader_name is None:
        try:
            leader_name = detect_classical_leader(output_dir, results_dir, mode=mode)
        except FileNotFoundError:
            leader_name = None
    out["classical_leader"] = leader_name

    fpv_path = run_report_path(output_dir, "fpocket_volume", mode)
    p2rank_path = run_report_path(output_dir, "p2rank", mode)
    leader_path = run_report_path(output_dir, leader_name, mode) if leader_name else None

    for paradigm in paradigms:
        pdir = paradigm_dir_name(paradigm)
        p_result: dict[str, Any] = {}

        if pdir == "classical":
            rand_path = run_report_path(output_dir, "random_noise", mode)
            prox_path = run_report_path(output_dir, "naive_proximity", mode)
            ta_paths = [run_report_path(output_dir, s, mode) for s in CLASSICAL_TRACK_A_SOLVERS if run_report_path(output_dir, s, mode).exists()]
            tb_paths = [run_report_path(output_dir, s, mode) for s in CLASSICAL_TRACK_B_SOLVERS if run_report_path(output_dir, s, mode).exists()]

            if rand_path.exists() and ta_paths:
                rep = compare_runs(
                    baseline_path=rand_path,
                    candidate_paths=ta_paths,
                    target_ids=target_ids,
                    holm_family_size=len(ta_paths),
                    global_holm_family_size=m_global,
                    out_json=udir / "classical_track_a_vs_random_noise.json",
                    seed=seed,
                )
                p_result["track_a_vs_random_noise"] = rep.model_dump(mode="json")
            if prox_path.exists() and ta_paths:
                rep = compare_runs(
                    baseline_path=prox_path,
                    candidate_paths=ta_paths,
                    target_ids=target_ids,
                    holm_family_size=len(ta_paths),
                    global_holm_family_size=m_global,
                    out_json=udir / "classical_track_a_vs_naive_proximity.json",
                    seed=seed,
                )
                p_result["track_a_vs_naive_proximity"] = rep.model_dump(mode="json")
            if rand_path.exists() and tb_paths:
                rep = compare_runs(
                    baseline_path=rand_path,
                    candidate_paths=tb_paths,
                    target_ids=target_ids,
                    holm_family_size=len(tb_paths),
                    global_holm_family_size=m_global,
                    out_json=udir / "classical_track_b_vs_random_noise.json",
                    seed=seed,
                )
                p_result["track_b_vs_random_noise"] = rep.model_dump(mode="json")
            tb_non_fpv = [p for p in tb_paths if p != fpv_path]
            if fpv_path.exists() and tb_non_fpv:
                rep = compare_runs(
                    baseline_path=fpv_path,
                    candidate_paths=tb_non_fpv,
                    target_ids=target_ids,
                    holm_family_size=len(tb_non_fpv),
                    global_holm_family_size=m_global,
                    out_json=udir / "classical_track_b_vs_fpocket_volume.json",
                    seed=seed,
                )
                p_result["track_b_vs_fpocket_volume"] = rep.model_dump(mode="json")
            detrend_pairs: list[dict[str, Any]] = []
            for base_name, det_name in CLASSICAL_DETRENDED_PAIRS:
                bp = run_report_path(output_dir, base_name, mode)
                dp = run_report_path(output_dir, det_name, mode)
                if bp.exists() and dp.exists():
                    drep = compare_runs(
                        baseline_path=bp,
                        candidate_paths=[dp],
                        target_ids=target_ids,
                        holm_family_size=len(CLASSICAL_DETRENDED_PAIRS),
                        global_holm_family_size=m_global,
                        seed=seed,
                    )
                    detrend_pairs.append(drep.comparisons[0].model_dump(mode="json"))
            p_result["detrending_ablation_pairs"] = detrend_pairs
        else:
            solvers = [s for s in solvers_for_paradigm(pdir, include_sanity=False) if run_report_path(output_dir, s, mode).exists()]
            cand_paths = [run_report_path(output_dir, s, mode) for s in solvers]
            m_paradigm = len(solvers)
            if fpv_path.exists() and cand_paths:
                rep = compare_runs(
                    baseline_path=fpv_path,
                    candidate_paths=cand_paths,
                    target_ids=target_ids,
                    holm_family_size=m_paradigm,
                    global_holm_family_size=m_global,
                    out_json=udir / f"{pdir}_vs_fpocket_volume_full.json",
                    seed=seed,
                )
                p_result["vs_fpocket_volume_full"] = rep.model_dump(mode="json")
            if leader_path and leader_path.exists() and cand_paths:
                rep = compare_runs(
                    baseline_path=leader_path,
                    candidate_paths=cand_paths,
                    target_ids=target_ids,
                    holm_family_size=m_paradigm,
                    global_holm_family_size=m_global,
                    out_json=udir / f"{pdir}_vs_{leader_name}_full.json",
                    seed=seed,
                )
                p_result["vs_classical_leader_full"] = rep.model_dump(mode="json")
            if pdir in ("deep_learning", "hybrid") and p2rank_path.exists() and cand_paths:
                rep = compare_runs(
                    baseline_path=p2rank_path,
                    candidate_paths=cand_paths,
                    target_ids=target_ids,
                    holm_family_size=m_paradigm,
                    global_holm_family_size=m_global,
                    out_json=udir / f"{pdir}_vs_p2rank_full.json",
                    seed=seed,
                )
                p_result["vs_p2rank_full"] = rep.model_dump(mode="json")

            # Per-solver zero-leakage L2/L3 and Strict-L0 comparisons
            zl_rows: list[dict[str, Any]] = []
            s0_rows: list[dict[str, Any]] = []
            for sname in solvers:
                cpath = run_report_path(output_dir, sname, mode)
                srep = EvaluationRunReport.model_validate_json(cpath.read_text(encoding="utf-8"))
                all_tids = [r.target_id for r in srep.records]
                uses_ml = srep.solver_metadata.uses_external_ml
                l2_tids = list(all_tids) if not uses_ml else [t for t in get_leakage_clean_targets(sname) if t in set(all_tids)]
                l0_tids = list(all_tids) if not uses_ml else [t for t in get_strict_l0_clean_targets(sname) if t in set(all_tids)]

                def _subset_cmp(
                    tids: list[str],
                    *,
                    cand_p: Path = cpath,
                    fam_m: int = m_paradigm,
                    paradigm_key: str = pdir,
                ) -> dict[str, Any]:
                    row_cmp: dict[str, Any] = {"n_clean": len(tids)}
                    if len(tids) < 2:
                        return row_cmp
                    if fpv_path.exists():
                        row_cmp["vs_fpocket_volume"] = compare_runs(
                            baseline_path=fpv_path,
                            candidate_paths=[cand_p],
                            target_ids=tids,
                            holm_family_size=fam_m,
                            global_holm_family_size=m_global,
                            seed=seed,
                        ).comparisons[0].model_dump(mode="json")
                    if leader_path and leader_path.exists():
                        row_cmp["vs_classical_leader"] = compare_runs(
                            baseline_path=leader_path,
                            candidate_paths=[cand_p],
                            target_ids=tids,
                            holm_family_size=fam_m,
                            global_holm_family_size=m_global,
                            seed=seed,
                        ).comparisons[0].model_dump(mode="json")
                    if paradigm_key in ("deep_learning", "hybrid") and p2rank_path.exists():
                        row_cmp["vs_p2rank"] = compare_runs(
                            baseline_path=p2rank_path,
                            candidate_paths=[cand_p],
                            target_ids=tids,
                            holm_family_size=fam_m,
                            global_holm_family_size=m_global,
                            seed=seed,
                        ).comparisons[0].model_dump(mode="json")
                    return row_cmp

                zl_rows.append({"solver_name": sname, "uses_external_ml": uses_ml, **_subset_cmp(l2_tids)})
                s0_rows.append({"solver_name": sname, "uses_external_ml": uses_ml, **_subset_cmp(l0_tids)})
            p_result["zero_leakage_l2_l3"] = zl_rows
            p_result["zero_leakage_strict_l0"] = s0_rows

        out["paradigms"][pdir] = p_result

    # Cross-paradigm champions head-to-head (when leaders exist across >=2 paradigms)
    champions: dict[str, str] = {}
    for pdir in CORE_PARADIGMS:
        best_s: str | None = None
        best_pr = -1.0
        for sname in solvers_for_paradigm(pdir, include_sanity=False):
            rp = run_report_path(output_dir, sname, mode)
            if not rp.exists():
                continue
            rep = EvaluationRunReport.model_validate_json(rp.read_text(encoding="utf-8"))
            pr = rep.aggregate_summary.get("overall", {}).get("mean_pr_auc")
            if pr is not None and float(pr) > best_pr:
                best_pr = float(pr)
                best_s = sname
        if best_s is not None:
            champions[pdir] = best_s

    h2h_rows: list[dict[str, Any]] = []
    champ_items = list(champions.items())
    pair_count = max(1, len(champ_items) * (len(champ_items) - 1) // 2)
    for i in range(len(champ_items)):
        for j in range(i + 1, len(champ_items)):
            p_a, s_a = champ_items[i]
            p_b, s_b = champ_items[j]
            rep_pair = compare_runs(
                baseline_path=run_report_path(output_dir, s_a, mode),
                candidate_paths=[run_report_path(output_dir, s_b, mode)],
                target_ids=target_ids,
                holm_family_size=pair_count,
                global_holm_family_size=m_global,
                seed=seed,
            )
            h2h_rows.append(
                {
                    "pair_id": f"{p_b}_vs_{p_a}",
                    "baseline_paradigm": p_a,
                    "baseline_solver": s_a,
                    "candidate_paradigm": p_b,
                    "candidate_solver": s_b,
                    "comparison": rep_pair.comparisons[0].model_dump(mode="json"),
                }
            )
    out["cross_paradigm_champions"] = {
        "champions": champions,
        "family_size_m": pair_count,
        "global_holm_family_size": m_global,
        "pairs": h2h_rows,
    }
    (udir / "comparisons_bundle.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _normalize_specificity_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy ``adaptive_false_alarm_rate`` into uniform ``adaptive_far``."""
    out = {k: v for k, v in row.items() if k != "per_target"}
    if "adaptive_far" not in out and "adaptive_false_alarm_rate" in out:
        out["adaptive_far"] = out.pop("adaptive_false_alarm_rate")
    else:
        out.pop("adaptive_false_alarm_rate", None)
    if out.get("taxonomy_group") == "classical_physics":
        out["taxonomy_group"] = "classical"
    return out


def distill_compact_results(
    paradigms: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
) -> dict[str, int]:
    """Distill uniform ``<= 256 KB`` summary, comparison, and ablation JSONs into ``results_dir``."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    results_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}

    bundle_path = unified_dir(output_dir) / "comparisons_bundle.json"
    comp_bundle = json.loads(bundle_path.read_text(encoding="utf-8")) if bundle_path.exists() else {}
    m_global = global_holm_family_size()

    for paradigm in paradigms:
        pdir = paradigm_dir_name(paradigm)
        solvers = [s for s in solvers_for_paradigm(pdir, include_sanity=(pdir == "classical")) if run_report_path(output_dir, s, mode).exists()]
        if not solvers:
            continue

        r3_path = ablation_report_path(output_dir, pdir, "r1_to_r3")
        r2_path = ablation_report_path(output_dir, pdir, "r1_to_r2")
        sp_path = specificity_summary_path(output_dir, pdir)
        r3_data = json.loads(r3_path.read_text(encoding="utf-8")) if r3_path.exists() else {}
        r2_data = json.loads(r2_path.read_text(encoding="utf-8")) if r2_path.exists() else {}
        sp_data = json.loads(sp_path.read_text(encoding="utf-8")) if sp_path.exists() else {}

        r3_by_solver = {r["solver_name"]: r for r in r3_data.get("solvers", [])}
        sp_by_solver = {r["solver_name"]: _normalize_specificity_row(r) for r in sp_data.get("solvers", [])}

        base_hdr = {
            **_base_stamp(manifest_sha256=manifest_sha, tier=LOCKED_TIER, eval_mode=mode, seed=seed, beta=beta),
            "taxonomy_group": pdir,
            "n_targets": len(manifest.entries),
            "global_holm_family_size": m_global,
        }

        solver_entries: dict[str, Any] = {}
        for sname in solvers:
            rep = EvaluationRunReport.model_validate_json(
                run_report_path(output_dir, sname, mode).read_text(encoding="utf-8")
            )
            ov = rep.aggregate_summary.get("overall", {})
            inv = rep.invariance_check or {}
            meta = rep.solver_metadata
            r3_row = r3_by_solver.get(sname, {})
            sp_row = sp_by_solver.get(sname, {})
            total_rt = sum(float(r.runtime_sec) for r in rep.records)

            uses_ml = meta.uses_external_ml
            l2_clean = get_leakage_clean_targets(sname) if uses_ml else None
            l0_clean = get_strict_l0_clean_targets(sname) if uses_ml else None

            solver_entries[sname] = {
                "solver_name": sname,
                "taxonomy_group": meta.taxonomy_group,
                "hybrid_subtype": meta.hybrid_subtype,
                "track": meta.track,
                "family": meta.family,
                "uses_external_ml": uses_ml,
                "uses_custom_graph": meta.uses_custom_graph,
                "uses_orthosteric_seed": meta.uses_orthosteric_seed,
                "r3_policy": meta.r3_policy,
                "n_evaluated": rep.n_evaluated,
                "n_failed": rep.n_failed,
                "invariance_passed": inv.get("passed"),
                "invariance_max_drift": _extract_invariance_max_drift(inv),
                "runtime_total_s": round(total_rt, 4),
                "mean_pr_auc": _extract_metrics(ov)["mean_pr_auc"],
                "overall": _extract_metrics(ov),
                "preformed": _extract_metrics(rep.aggregate_summary.get("preformed", {})),
                "cryptic": _extract_metrics(rep.aggregate_summary.get("cryptic", {})),
                "zero_leakage_summary": (
                    {
                        "n_l2_l3_clean": len(l2_clean) if l2_clean is not None else None,
                        "n_strict_l0_clean": len(l0_clean) if l0_clean is not None else None,
                    }
                    if uses_ml
                    else None
                ),
                "r1_to_r3_summary": (
                    {
                        "r3_compatibility": r3_row.get("r3_compatibility"),
                        "r3_n_ok": r3_row.get("r3_n_ok"),
                        "r3_mean_pr_auc": r3_row.get("r3_mean_pr_auc"),
                        "delta_pr_auc": r3_row.get("delta_pr_auc"),
                    }
                    if r3_row
                    else None
                ),
                "specificity_summary": (
                    {
                        "status": sp_row.get("status"),
                        "z_spatial_sep_auroc": sp_row.get("z_spatial_sep_auroc"),
                        "size_residualized_sep_auroc": sp_row.get("size_residualized_sep_auroc"),
                        "adaptive_far": sp_row.get("adaptive_far"),
                        "n_false_alarms": sp_row.get("n_false_alarms"),
                    }
                    if sp_row
                    else None
                ),
            }

        summary_path = results_dir / f"{pdir}_tier1_summary.json"
        written[summary_path.name] = _write_compact_json(
            summary_path,
            {**base_hdr, "n_solvers": len(solver_entries), "solvers": solver_entries},
        )

        # Ablations + normalized specificity calibration
        abl_payload: dict[str, Any] = {
            **base_hdr,
            "r1_to_r3_ablation": list(r3_by_solver.values()),
            "aux_rigid_negatives_calibration": list(sp_by_solver.values()),
        }
        if r2_data:
            abl_payload["r1_to_r2_ablation"] = r2_data.get("solvers", [])
        abl_path = results_dir / f"{pdir}_tier1_ablations.json"
        written[abl_path.name] = _write_compact_json(abl_path, abl_payload)

        # Paradigm comparisons (splitting DL zero-leakage into dedicated file to stay <= 150 KB)
        p_comp = (comp_bundle.get("paradigms") or {}).get(pdir)
        if p_comp:
            comp_payload: dict[str, Any] = {
                **base_hdr,
                "classical_leader": comp_bundle.get("classical_leader"),
            }
            if pdir == "classical":
                comp_payload["families"] = {
                    fam_key: _compact_compare_report(p_comp[fam_key])
                    for fam_key in (
                        "track_a_vs_random_noise",
                        "track_a_vs_naive_proximity",
                        "track_b_vs_fpocket_volume",
                        "track_b_vs_random_noise",
                    )
                    if fam_key in p_comp
                }
                comp_payload["detrending_ablation_pairs"] = [
                    _compact_comparison_entry(c) for c in p_comp.get("detrending_ablation_pairs", [])
                ]
            else:
                for key in ("vs_fpocket_volume_full", "vs_classical_leader_full", "vs_p2rank_full"):
                    if key in p_comp:
                        comp_payload[key] = _compact_compare_report(p_comp[key])

                def _compact_zl(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
                    return [
                        {
                            "solver_name": r["solver_name"],
                            "uses_external_ml": r.get("uses_external_ml"),
                            "n_clean": r.get("n_clean"),
                            "vs_fpocket_volume": _compact_comparison_entry(r.get("vs_fpocket_volume")),
                            "vs_classical_leader": _compact_comparison_entry(r.get("vs_classical_leader")),
                            "vs_p2rank": _compact_comparison_entry(r.get("vs_p2rank")),
                        }
                        for r in rows
                    ]

                if pdir == "deep_learning":
                    dl_leak_payload = {
                        **base_hdr,
                        "classical_leader": comp_bundle.get("classical_leader"),
                        "zero_leakage_l2_l3": _compact_zl(p_comp.get("zero_leakage_l2_l3", [])),
                        "zero_leakage_strict_l0": _compact_zl(p_comp.get("zero_leakage_strict_l0", [])),
                    }
                    dl_leak_path = results_dir / "deep_learning_tier1_leakage_comparisons.json"
                    written[dl_leak_path.name] = _write_compact_json(dl_leak_path, dl_leak_payload)
                    comp_payload["zero_leakage_comparisons_ref"] = "deep_learning_tier1_leakage_comparisons.json"
                else:
                    comp_payload["zero_leakage_l2_l3"] = _compact_zl(p_comp.get("zero_leakage_l2_l3", []))
                    comp_payload["zero_leakage_strict_l0"] = _compact_zl(p_comp.get("zero_leakage_strict_l0", []))

            comp_path = results_dir / f"{pdir}_tier1_comparisons.json"
            written[comp_path.name] = _write_compact_json(comp_path, comp_payload)

    # Cross-paradigm champions head-to-head file
    champs = comp_bundle.get("cross_paradigm_champions")
    if champs and champs.get("pairs"):
        champs_payload = {
            **_base_stamp(manifest_sha256=manifest_sha, tier=LOCKED_TIER, eval_mode=mode, seed=seed, beta=beta),
            "champions": champs.get("champions", {}),
            "family_size_m": champs.get("family_size_m"),
            "global_holm_family_size": champs.get("global_holm_family_size", m_global),
            "pairs": [
                {
                    "pair_id": p["pair_id"],
                    "baseline_paradigm": p["baseline_paradigm"],
                    "baseline_solver": p["baseline_solver"],
                    "candidate_paradigm": p["candidate_paradigm"],
                    "candidate_solver": p["candidate_solver"],
                    "comparison": _compact_comparison_entry(p.get("comparison")),
                }
                for p in champs.get("pairs", [])
            ],
        }
        champs_path = results_dir / "cross_paradigm_champions.json"
        written[champs_path.name] = _write_compact_json(champs_path, champs_payload)

    return written


def build_parser() -> argparse.ArgumentParser:
    """Build the unified CLI argument parser for ``scripts/run_benchmarks.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Unified benchmark runner across classical, traditional_ml, deep_learning, "
            "hybrid, and quantum paradigms on locked v1.2 tier1_dev & aux_rigid_negatives."
        )
    )
    parser.add_argument(
        "--paradigm",
        choices=list(PARADIGM_CHOICES),
        default="all",
        help="Target paradigm to run (default: all).",
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        default=None,
        help="Optional solver subset (space- and/or comma-separated).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional tier1_dev target ID subset (space- and/or comma-separated).",
    )
    parser.add_argument(
        "--neg-targets",
        nargs="+",
        default=None,
        help="Optional aux_rigid_negatives target ID subset for specificity runs.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        help="Stages to execute: full, specificity, ablations, compare, distill, all (space/comma-separated).",
    )
    parser.add_argument("--mode", choices=["fast", "full"], default="full")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--stall-timeout-sec", type=float, default=DEFAULT_STALL_TIMEOUT_SEC)
    parser.add_argument(
        "--n-spatial-permutations",
        type=int,
        default=DEFAULT_N_SPATIAL_PERMUTATIONS,
    )
    parser.add_argument(
        "--verify-invariance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify SE(3)+permutation invariance during evaluation (default: True).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory for raw evaluation artifacts (default: outputs/runs).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for distilled <= 250 KB JSON ledgers (default: experiments/results).",
    )
    parser.add_argument(
        "--classical-leader",
        type=str,
        default=None,
        help="Override auto-detected Track B Pure Classical #1 leader.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip evaluation/specificity when output JSON already exists.",
    )
    return parser


def resolve_stages(raw_stages: list[str] | None) -> list[str]:
    """Validate and expand CLI ``--stages`` tokens."""
    tokens = parse_token_list(raw_stages) or ["all"]
    invalid = [s for s in tokens if s not in STAGE_CHOICES]
    if invalid:
        raise ValueError(f"Unknown stage(s): {invalid}. Expected subset of {STAGE_CHOICES}.")
    if "all" in tokens:
        return ["full", "specificity", "ablations", "compare", "distill"]
    return tokens


def resolve_solvers_and_paradigms(
    paradigm: str,
    raw_solvers: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Resolve explicit solver list and active paradigm list from CLI flags."""
    explicit_solvers = parse_token_list(raw_solvers)
    if explicit_solvers is not None:
        all_known = set(list_solver_names(include_sanity=True))
        unknown = [s for s in explicit_solvers if s not in all_known]
        if unknown:
            raise ValueError(f"Unknown solver(s): {unknown}")
        paradigms: list[str] = []
        for s in explicit_solvers:
            pdir = solver_paradigm_dir(s)
            if pdir not in paradigms:
                paradigms.append(pdir)
        return explicit_solvers, paradigms

    if paradigm == "all":
        paradigms = list(CORE_PARADIGMS)
        if list_solver_names("quantum_propagator"):
            paradigms.append("quantum")
        return list(solvers_for_paradigm("all", include_sanity=True)), paradigms

    solvers = list(solvers_for_paradigm(paradigm, include_sanity=(paradigm == "classical")))
    return solvers, [paradigm_dir_name(paradigm)]


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        stages = resolve_stages(args.stages)
        solver_names, paradigms = resolve_solvers_and_paradigms(args.paradigm, args.solvers)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    target_ids = parse_token_list(args.targets)
    neg_target_ids = parse_token_list(args.neg_targets)
    output_dir = args.output_dir.resolve()
    results_dir = args.results_dir.resolve()

    if not solver_names and any(s in stages for s in ("full", "specificity", "ablations")):
        print(f"No registered solvers found for paradigm={args.paradigm!r}; nothing to run.")
        return 0

    if "full" in stages:
        run_full_evaluations(
            solver_names,
            output_dir=output_dir,
            target_ids=target_ids,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
            stall_timeout_sec=args.stall_timeout_sec,
            verify_invariance=args.verify_invariance,
            skip_existing=args.skip_existing,
        )

    if "specificity" in stages:
        spec_solvers = solver_names
        if args.solvers is None and args.paradigm in ("classical", "all"):
            # Skip detrended classical variants during default specificity calibration
            detrended = {d for _, d in CLASSICAL_DETRENDED_PAIRS}
            spec_solvers = [s for s in spec_solvers if s not in detrended]
        run_specificity_stage(
            spec_solvers,
            output_dir=output_dir,
            target_ids=target_ids,
            neg_target_ids=neg_target_ids,
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
            stall_timeout_sec=args.stall_timeout_sec,
            n_spatial_permutations=args.n_spatial_permutations,
            skip_existing=args.skip_existing,
        )

    if "ablations" in stages:
        abl_solvers = solver_names
        if args.solvers is None and args.paradigm in ("classical", "all"):
            keep_classical = set(CLASSICAL_STANDARD_SOLVERS)
            abl_solvers = [
                s
                for s in abl_solvers
                if solver_paradigm_dir(s) != "classical" or s in keep_classical
            ]
        run_r1_to_r3_ablations(
            abl_solvers,
            output_dir=output_dir,
            target_ids=target_ids,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
        )

    if "compare" in stages:
        run_comparisons_stage(
            paradigms,
            output_dir=output_dir,
            results_dir=results_dir,
            classical_leader=args.classical_leader,
            target_ids=target_ids,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
        )

    if "distill" in stages:
        written = distill_compact_results(
            paradigms,
            output_dir=output_dir,
            results_dir=results_dir,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
        )
        for fname, nbytes in sorted(written.items()):
            print(f"[DISTILL] {fname:46s} {nbytes:7,d} B / {MAX_EXPERIMENT_JSON_BYTES:,d} B")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
