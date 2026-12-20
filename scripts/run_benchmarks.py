"""Unified 5-Paradigm benchmark runner on locked v1.3 tier1_dev, aux_rigid_negatives, and aux_kinase_allostery.

Single registry-driven CLI covering all 5 MECE paradigms (``classical``,
``traditional_ml``, ``deep_learning``, ``hybrid``, ``quantum``), opt-in
quarantined PAVA-detrended companions (``--include-ablations``), and external
collaborator solver specs (``submissions/<name>/solver.py:ClassName`` or
``pkg.module:ClassName``) under ``evalpipe 0.6.0`` / Protocol v3.5.

Directory layout under ``--output-dir`` (default: gitignored ``outputs/runs``):
- ``<output-dir>/<paradigm>/runs/<solver>_tier1_<mode>.json``
- ``<output-dir>/<paradigm>/kinase/<solver>_aux_kinase_<mode>.json``
- ``<output-dir>/<paradigm>/specificity/<solver>_specificity.json``
- ``<output-dir>/<paradigm>/specificity/<paradigm>_specificity.json``
- ``<output-dir>/<paradigm>/ablations/<paradigm>_r1_to_r2_ablation.json``
- ``<output-dir>/<paradigm>/ablations/<paradigm>_r1_to_r3_ablation.json``
- ``<output-dir>/unified/`` (raw ``evalpipe compare`` & cross-paradigm outputs)

Compact Pydantic-validated Schema v4.0.0 panel-separated ledgers (strictly ``<= 256,000``
bytes each) are written under ``--results-dir`` (default: ``experiments/results``):
- ``<paradigm>_tier1_summary.json`` (``DistilledSolverSummary.to_compact_dict()``)
- ``<paradigm>_tier1_comparisons.json`` (``DistilledParadigmComparisonsReport``)
- ``<paradigm>_tier1_leakage_comparisons.json`` (``DistilledLeakageComparisonReport`` for ML-bearing paradigms)
- ``<paradigm>_tier1_ablations.json`` (R1->R2 and R1->R3 degradation ablations)
- ``<paradigm>_aux_rigid_specificity.json`` (``DistilledSpecificityPanelReport``)
- ``<paradigm>_aux_kinase_summary.json`` (when ``aux_kinase_allostery`` runs exist)
- ``cross_paradigm_tier1_champions.json`` (``DistilledCrossParadigmChampions``)

NEVER reads or evaluates ``tier2_holdout`` or ``tier3_challenge``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
from pydantic import BaseModel

from allostery.registry import (
    ABLATION_COMPANION_PAIRS,
    PARADIGM_ALIASES,
    get_solver_spec,
    get_tier1_leakage_clean_targets,
    get_tier1_strict_l0_clean_targets,
    is_ablation_solver,
    list_solvers,
    total_active_solvers,
)
from evalpipe import (
    DATASET_VERSION,
    DISTILLED_SCHEMA_VERSION,
    HARNESS_VERSION,
    PROTOCOL_VERSION,
)
from evalpipe.compare import compare_runs
from evalpipe.contract import (
    FAILED_STATUSES,
    ComparisonReport,
    DistilledChampionPair,
    DistilledComparisonEntry,
    DistilledComparisonReport,
    DistilledCrossParadigmChampions,
    DistilledLeakageComparisonReport,
    DistilledParadigmComparisonsReport,
    DistilledSolverSummary,
    DistilledSpecificityPanelReport,
    DistilledSpecificitySolverRow,
    DistilledZeroLeakageRow,
    EvaluationRunReport,
    PairwiseComparisonResult,
    SolverMetadata,
    SolverOutput,
    SpecificityReport,
    TargetEvalRecord,
    TargetFailureStatus,
    distill_comparison_entry,
    distill_comparison_report,
    distill_solver_summary,
)
from evalpipe.hygiene import (
    build_structural_graph,
    degrade_structure_to_r2,
    degrade_structure_to_r3,
    load_and_clean_structure,
)
from evalpipe.invariance import align_solver_output
from evalpipe.manifests import (
    entry_seq_bounds,
    load_manifest,
    verify_manifest_hashes,
)
from evalpipe.metrics import (
    compute_auroc,
    compute_pr_auc,
    evaluate_top5_hits,
)
from evalpipe.models import TierManifest
from evalpipe.projection import (
    build_surface_and_distal_mask,
    project_cleaned_structure,
)
from evalpipe.runner import (
    MANIFEST_REL_PATHS,
    evaluate_solver,
    load_solver,
)
from evalpipe.specificity import evaluate_specificity
from evalpipe.stats import holm_bonferroni
from evalpipe.watchdog import (
    SolverComputeCeilingError,
    SolverStallError,
    run_solver_with_watchdog,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCKED_TIER: Literal["tier1_dev"] = "tier1_dev"
RIGID_NEG_TIER: Literal["aux_rigid_negatives"] = "aux_rigid_negatives"
AUX_KINASE_TIER: Literal["aux_kinase_allostery"] = "aux_kinase_allostery"
AllowedEvalTier = Literal["tier1_dev", "aux_kinase_allostery"]
ALLOWED_EVAL_TIERS: tuple[str, ...] = (LOCKED_TIER, AUX_KINASE_TIER)

SCHEMA_VERSION = DISTILLED_SCHEMA_VERSION
DEFAULT_SEED = 42
DEFAULT_BETA = 0.5
DEFAULT_TIMEOUT_SEC = 7200.0
DEFAULT_STALL_TIMEOUT_SEC = 300.0
DEFAULT_N_SPATIAL_PERMUTATIONS = 50
DEFAULT_PSEUDO_PATCH_SIZE = 12
MAX_EXPERIMENT_JSON_BYTES = 256_000
CLEAN_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
ALLOW_DIRTY_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}(?:-dirty)?$")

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
    "quantum",
)
STAGE_CHOICES: tuple[str, ...] = (
    "full",
    "specificity",
    "ablations",
    "r1_to_r2",
    "r1_to_r3",
    "kinase",
    "compare",
    "distill",
    "all",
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


@dataclass(frozen=True)
class ExternalSolverBinding:
    """Resolved runtime metadata for an external collaborator solver spec."""

    solver_name: str
    spec: str
    taxonomy_group: str
    paradigm_dir: str
    metadata: SolverMetadata
    canonical_identity: tuple[str, str] = ("", "")


_EXTERNAL_SOLVERS: dict[str, ExternalSolverBinding] = {}


def is_external_solver_spec(token: str) -> bool:
    """Return True iff ``token`` is a dynamic ``path.py:ClassName`` or ``pkg.module:ClassName`` spec."""
    return ":" in token


def clear_external_solver_cache() -> None:
    """Clear dynamically bound external collaborator solver specs (primarily for test isolation)."""
    _EXTERNAL_SOLVERS.clear()


def _canonical_external_solver_identity(
    spec: str,
    solver_obj: Any,
    *,
    base_dir: Path = REPO_ROOT,
) -> tuple[str, str]:
    """Return canonical ``(resolved_file_or_module, class_name)`` identity for an external solver spec."""
    target_ref, class_name = spec.rsplit(":", 1)
    target_ref = target_ref.strip()
    class_name = class_name.strip()
    root = Path(base_dir).resolve()
    candidate = Path(target_ref)
    if not candidate.is_absolute() and not candidate.exists():
        alt = root / target_ref
        if alt.exists():
            candidate = alt
    if target_ref.endswith(".py") or candidate.is_file():
        return (str(candidate.resolve()), class_name)
    mod = sys.modules.get(type(solver_obj).__module__)
    mod_file = getattr(mod, "__file__", None) if mod is not None else None
    if isinstance(mod_file, str) and Path(mod_file).is_file():
        return (str(Path(mod_file).resolve()), class_name)
    return (target_ref, class_name)


def resolve_external_solver_spec(
    spec: str,
    *,
    base_dir: Path = REPO_ROOT,
) -> ExternalSolverBinding:
    """Load an external solver spec via ``evalpipe.runner.load_solver`` and cache its routing metadata."""
    solver_obj, _ = load_solver(spec, base_dir=base_dir)
    meta = SolverMetadata.model_validate(solver_obj.metadata)
    sname = meta.solver_name.strip()
    if not sname or "/" in sname or "\\" in sname or ":" in sname:
        raise ValueError(
            f"External solver {spec!r} has invalid solver_name {meta.solver_name!r} "
            "(must be a non-empty filesystem-safe identifier without '/', '\\\\', or ':')."
        )
    builtin_names = set(list_solvers(include_sanity=True, include_ablations=True))
    if sname in builtin_names:
        raise ValueError(
            f"External solver {spec!r} declares solver_name {sname!r}, which collides with a built-in "
            "allostery.registry solver (choose a unique solver_name; shadowing built-in baselines is forbidden)."
        )
    canon_id = _canonical_external_solver_identity(spec, solver_obj, base_dir=base_dir)
    existing = _EXTERNAL_SOLVERS.get(sname)
    if existing is not None and existing.canonical_identity != canon_id:
        raise ValueError(
            f"Duplicate external solver_name {sname!r}: spec {spec!r} ({canon_id[0]}:{canon_id[1]}) "
            f"collides with already-registered external spec {existing.spec!r} "
            f"({existing.canonical_identity[0]}:{existing.canonical_identity[1]})."
        )
    pdir = paradigm_dir_name(meta.taxonomy_group)
    binding = ExternalSolverBinding(
        solver_name=sname,
        spec=spec,
        taxonomy_group=meta.taxonomy_group,
        paradigm_dir=pdir,
        metadata=meta,
        canonical_identity=canon_id,
    )
    _EXTERNAL_SOLVERS[sname] = binding
    return binding


@contextmanager
def _scoped_external_solvers(extra_solvers: list[str] | None) -> Iterator[None]:
    """Scope ``_EXTERNAL_SOLVERS`` strictly to ``extra_solvers`` when explicitly supplied."""
    if extra_solvers is None:
        yield
        return
    saved = dict(_EXTERNAL_SOLVERS)
    builtin_names = set(list_solvers(include_sanity=True, include_ablations=True))
    try:
        _EXTERNAL_SOLVERS.clear()
        for raw_ext in extra_solvers:
            if is_external_solver_spec(raw_ext):
                resolve_external_solver_spec(raw_ext)
            elif raw_ext in saved:
                binding = saved[raw_ext]
                existing = _EXTERNAL_SOLVERS.get(binding.solver_name)
                if existing is not None and existing.canonical_identity != binding.canonical_identity:
                    raise ValueError(
                        f"Duplicate external solver_name {binding.solver_name!r}: "
                        f"{binding.spec!r} collides with {existing.spec!r}."
                    )
                _EXTERNAL_SOLVERS[binding.solver_name] = binding
            elif raw_ext not in builtin_names:
                raise ValueError(
                    f"Unknown extra_solvers entry {raw_ext!r}: expected an external 'path.py:ClassName' / "
                    "'pkg.module:ClassName' spec or a bound external solver_name."
                )
        yield
    finally:
        _EXTERNAL_SOLVERS.clear()
        _EXTERNAL_SOLVERS.update(saved)


def _external_tokens_from_solver_list(solver_names: list[str]) -> list[str]:
    """Extract external solver specs and already-bound external solver names for scoped binding."""
    return [s for s in solver_names if is_external_solver_spec(s) or s in _EXTERNAL_SOLVERS]


def _external_bindings_for_paradigm(paradigm: str) -> dict[str, ExternalSolverBinding]:
    """Return cached external collaborator solver bindings routed to ``paradigm``."""
    pdir = paradigm_dir_name(paradigm)
    return {sname: b for sname, b in _EXTERNAL_SOLVERS.items() if b.paradigm_dir == pdir}


def _is_classical_track_a_comparable(meta: SolverMetadata) -> bool:
    """Return True iff a classical solver belongs in Track A comparison families.

    Matches ``evalpipe.compare._track_parity``: Track A solvers and canonical-graph
    Track C solvers (``not uses_custom_graph and not uses_external_ml and consumes_canonical_graph``)
    are comparable against Track A baselines (``random_noise`` / ``naive_proximity``).
    """
    if meta.track == "A":
        return True
    if meta.track == "C":
        consumes_canon = (
            bool(meta.consumes_canonical_graph)
            if meta.consumes_canonical_graph is not None
            else (not meta.uses_custom_graph)
        )
        return (not meta.uses_custom_graph) and (not meta.uses_external_ml) and consumes_canon
    return False


def _classical_comparison_track_lists(
    extra_classical_names: list[str] | set[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], list[str]]:
    """Partition active classical solvers (Track A/B/C built-ins + external) into Track A and Track B families."""
    ta_names = list(list_solvers("classical", track="A", include_ablations=False))
    tb_names = list(list_solvers("classical", track="B", include_ablations=False))

    def _route_meta(sname: str, meta: SolverMetadata | None) -> None:
        if meta is not None and _is_classical_track_a_comparable(meta):
            if sname not in ta_names:
                ta_names.append(sname)
        elif sname not in tb_names:
            tb_names.append(sname)

    for tc_name in list_solvers("classical", track="C", include_ablations=False):
        tc_meta: SolverMetadata | None = None
        try:
            tc_spec = get_solver_spec(tc_name, include_ablations=False)
            tc_meta = SolverMetadata.model_validate(tc_spec.load()().metadata)
        except (KeyError, ValueError, TypeError, ImportError, AttributeError):
            tc_meta = None
        _route_meta(tc_name, tc_meta)

    ext_names = (
        list(extra_classical_names)
        if extra_classical_names is not None
        else list(_external_bindings_for_paradigm("classical"))
    )
    for ext_name in ext_names:
        ext_binding = _EXTERNAL_SOLVERS.get(ext_name)
        _route_meta(ext_name, ext_binding.metadata if ext_binding is not None else None)
    return ta_names, tb_names


def _normalize_solver_token(token: str, *, base_dir: Path = REPO_ROOT) -> str:
    """Resolve an external ``path:Class`` spec to its validated ``solver_name``, or return a registry slug."""
    if is_external_solver_spec(token):
        return resolve_external_solver_spec(token, base_dir=base_dir).solver_name
    return token


def global_holm_family_size() -> int:
    """Return canonical active non-control baseline family size (global Holm ``m_global``)."""
    return total_active_solvers(include_sanity=False, include_ablations=False)


def paradigm_dir_name(taxonomy_group: str) -> str:
    """Map a canonical taxonomy group to its uniform ``outputs/runs/<paradigm>`` directory name."""
    norm = PARADIGM_ALIASES.get(taxonomy_group.strip().lower(), taxonomy_group.strip().lower())
    if norm in ("classical", "sanity_control"):
        return "classical"
    if norm in ("quantum", "quantum_propagator"):
        return "quantum"
    return norm


def solver_spec_string(solver_name: str) -> str:
    """Return the ``module:ClassName`` or ``path.py:ClassName`` spec string for a solver."""
    if is_external_solver_spec(solver_name):
        return resolve_external_solver_spec(solver_name).spec
    ext = _EXTERNAL_SOLVERS.get(solver_name)
    if ext is not None:
        return ext.spec
    spec = get_solver_spec(solver_name, include_ablations=True)
    return f"{spec.module_path}:{spec.class_name}"


def solver_paradigm_dir(solver_name: str) -> str:
    """Resolve the canonical ``outputs/runs/<paradigm>`` directory for a registered or external solver."""
    if is_external_solver_spec(solver_name):
        return resolve_external_solver_spec(solver_name).paradigm_dir
    ext = _EXTERNAL_SOLVERS.get(solver_name)
    if ext is not None:
        return ext.paradigm_dir
    spec = get_solver_spec(solver_name, include_ablations=True)
    return paradigm_dir_name(spec.taxonomy_group)


def solvers_for_paradigm(
    paradigm: str,
    *,
    include_sanity: bool = True,
    include_ablations: bool = False,
) -> tuple[str, ...]:
    """Return registered solvers belonging to a CLI paradigm selection."""
    key = paradigm.strip().lower()
    if key == "all":
        names: list[str] = []
        if include_sanity:
            names.extend(list_solvers("sanity_control", include_ablations=include_ablations))
        for grp in CORE_PARADIGMS:
            names.extend(list_solvers(grp, include_ablations=include_ablations))
        return tuple(names)
    if key == "classical":
        base = list(list_solvers("sanity_control")) if include_sanity else []
        return tuple(base + list(list_solvers("classical", include_ablations=include_ablations)))
    norm = PARADIGM_ALIASES.get(key)
    if norm is None:
        raise ValueError(f"Unknown paradigm {paradigm!r}; expected one of {PARADIGM_CHOICES}")
    return list_solvers(norm, include_ablations=include_ablations)


def run_report_path(
    output_dir: Path,
    solver_name: str,
    mode: str = "full",
    tier: AllowedEvalTier = LOCKED_TIER,
) -> Path:
    """Return canonical evaluation report path for ``tier1_dev`` or ``aux_kinase_allostery``."""
    pdir = solver_paradigm_dir(solver_name)
    if tier == AUX_KINASE_TIER:
        return output_dir / pdir / "kinase" / f"{solver_name}_aux_kinase_{mode}.json"
    if tier != LOCKED_TIER:
        raise ValueError(f"Unsupported benchmark tier {tier!r}; allowed: {ALLOWED_EVAL_TIERS}")
    return output_dir / pdir / "runs" / f"{solver_name}_tier1_{mode}.json"


def subset_run_report_path(
    output_dir: Path,
    solver_name: str,
    mode: str = "full",
    tier: AllowedEvalTier = LOCKED_TIER,
) -> Path:
    """Return isolated subset evaluation report path so partial runs never overwrite full-cohort files."""
    canon = run_report_path(output_dir, solver_name, mode=mode, tier=tier)
    return canon.parent / "subsets" / canon.name


def kinase_report_path(output_dir: Path, solver_name: str, mode: str = "full") -> Path:
    """Return canonical path ``<output_dir>/<paradigm>/kinase/<solver>_aux_kinase_<mode>.json``."""
    return run_report_path(output_dir, solver_name, mode=mode, tier=AUX_KINASE_TIER)


def specificity_report_path(output_dir: Path, solver_name: str) -> Path:
    """Return canonical path ``<output_dir>/<paradigm>/specificity/<solver>_specificity.json``."""
    pdir = solver_paradigm_dir(solver_name)
    return output_dir / pdir / "specificity" / f"{solver_name}_specificity.json"


def subset_specificity_report_path(output_dir: Path, solver_name: str) -> Path:
    """Return isolated subset specificity report path so partial runs never overwrite full-cohort files."""
    canon = specificity_report_path(output_dir, solver_name)
    return canon.parent / "subsets" / canon.name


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


def comparison_output_dir(
    output_dir: Path,
    *,
    mode: str = "full",
    is_subset: bool = False,
) -> Path:
    """Return mode- and subset-isolated directory under ``<output_dir>/unified``."""
    base = unified_dir(output_dir) if mode == "full" else (unified_dir(output_dir) / mode)
    return (base / "subsets") if is_subset else base


def comparisons_bundle_path(
    output_dir: Path,
    *,
    mode: str = "full",
    is_subset: bool = False,
) -> Path:
    """Return mode- and subset-isolated ``comparisons_bundle.json`` path."""
    return comparison_output_dir(output_dir, mode=mode, is_subset=is_subset) / "comparisons_bundle.json"


def _git_commit_sha(repo_root: Path = REPO_ROOT) -> str:
    """Return short HEAD commit SHA, appending ``-dirty`` whenever uncommitted changes exist or status fails."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = proc.stdout.strip() if proc.returncode == 0 else ""
    if not CLEAN_GIT_SHA_RE.match(sha):
        return "unknown"
    try:
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return f"{sha}-dirty"
    if st.returncode != 0 or st.stdout.strip():
        return f"{sha}-dirty"
    return sha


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
    git_commit_sha: str | None = None,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Build canonical Protocol v3.5 / v1.3 metadata header for runner and distilled JSONs."""
    return {
        "schema_version": SCHEMA_VERSION,
        "harness_version": HARNESS_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "dataset_version": DATASET_VERSION,
        "git_commit_sha": git_commit_sha if git_commit_sha is not None else _git_commit_sha(),
        "timestamp_utc": (
            timestamp_utc if timestamp_utc is not None else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        ),
        "dataset_tier": tier,
        "manifest_sha256": manifest_sha256,
        "eval_mode": eval_mode,
        "seed": int(seed),
        "beta": float(beta),
    }


def _load_and_verify_tier_manifest(
    root: Path,
    tier: str,
) -> tuple[TierManifest, str, dict[str, str]]:
    """Verify locked manifest SHA-256 digests and load a non-holdout tier manifest via public evalpipe APIs."""
    if tier not in MANIFEST_REL_PATHS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(MANIFEST_REL_PATHS)}")
    if tier not in (*ALLOWED_EVAL_TIERS, RIGID_NEG_TIER):
        raise PermissionError(
            f"Holdout guard: tier {tier!r} is locked; scripts/run_benchmarks.py only loads "
            f"{(*ALLOWED_EVAL_TIERS, RIGID_NEG_TIER)}."
        )
    hashes_path = root / "data" / "benchmarks" / "manifest_hashes.json"
    if not hashes_path.exists():
        raise FileNotFoundError(f"Missing manifest hashes file: {hashes_path}")
    verify_results = verify_manifest_hashes(hashes_path, base_dir=root)
    if not verify_results or not all(verify_results.values()):
        failed = [k for k, ok in verify_results.items() if not ok]
        raise RuntimeError(
            f"Benchmark manifest hash verification failed "
            f"({sum(verify_results.values())}/{len(verify_results)} OK): {failed}"
        )
    raw_hashes = _loads_strict_json(hashes_path.read_text(encoding="utf-8"))
    mapping = raw_hashes["files"] if isinstance(raw_hashes, dict) and "files" in raw_hashes else raw_hashes
    if not isinstance(mapping, dict):
        raise RuntimeError(f"Malformed manifest_hashes.json (expected mapping): {hashes_path}")
    manifest_hashes = {str(k): str(v) for k, v in mapping.items()}
    rel_path = MANIFEST_REL_PATHS[tier]
    if not verify_results.get(rel_path) or not manifest_hashes.get(rel_path):
        raise RuntimeError(f"Requested tier {tier!r} ({rel_path}) is missing from or unverified in {hashes_path}.")
    manifest = load_manifest(root / rel_path)
    return manifest, manifest_hashes[rel_path], manifest_hashes


_TModel = TypeVar("_TModel", bound=BaseModel)


def _reject_nonfinite_json_constant(token: str) -> Any:
    """Reject non-standard JSON constants (``NaN``, ``Infinity``, ``-Infinity``) during ``json.loads``."""
    raise ValueError(f"Non-standard JSON constant {token!r} is forbidden")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON object keys during strict RFC-8259 ``json.loads``."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key {k!r} is forbidden")
        out[k] = v
    return out


def _loads_strict_json(text: str) -> Any:
    """Parse strict RFC-8259 JSON rejecting ``NaN``/``Infinity`` constants and duplicate object keys."""
    return json.loads(
        text,
        parse_constant=_reject_nonfinite_json_constant,
        object_pairs_hook=_reject_duplicate_json_keys,
    )


def _load_strict_model_json(path: Path, model_cls: type[_TModel]) -> _TModel:
    """Read and validate a Pydantic JSON report via strict RFC-8259 parsing."""
    payload = _loads_strict_json(path.read_text(encoding="utf-8"))
    return model_cls.model_validate(payload)


def _contains_nonfinite_float(obj: Any) -> bool:
    """Return True if ``obj`` recursively contains any non-finite float (``NaN``/``Inf``)."""
    if isinstance(obj, bool) or obj is None:
        return False
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_contains_nonfinite_float(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_nonfinite_float(v) for v in obj)
    return False


def _extract_invariance_max_drift(inv: dict[str, Any] | None) -> float | None:
    """Read the canonical ``max_abs_score_drift`` key emitted by ``evalpipe.runner``."""
    if not isinstance(inv, dict):
        return None
    return _finite_float(inv.get("max_abs_score_drift"))


def _resolve_clean_targets(
    solver_name: str,
    meta: SolverMetadata,
    *,
    strict_l0: bool = False,
) -> list[str] | None:
    """Resolve L2/L3 or Strict-L0 clean target IDs for ``uses_external_ml=True`` solvers."""
    if not meta.uses_external_ml:
        return None
    table = get_tier1_strict_l0_clean_targets() if strict_l0 else get_tier1_leakage_clean_targets()
    raw = table.get(solver_name)
    if raw is not None:
        return list(raw)
    if not strict_l0 and meta.leakage_clean_targets is not None:
        return list(meta.leakage_clean_targets)
    return None


def _summarize_subset_records(records: list[TargetEvalRecord]) -> dict[str, Any]:
    """Compute overall, preformed, and cryptic means plus failure counts from ``TargetEvalRecord`` objects."""

    def _agg(subset: list[TargetEvalRecord]) -> dict[str, Any]:
        scored = [r for r in subset if r.pr_auc is not None and r.auroc is not None]
        if not scored:
            return {
                "n": 0,
                "n_ok": 0,
                "n_failed": sum(1 for r in subset if r.status in FAILED_STATUSES),
                "mean_pr_auc": None,
                "mean_auroc": None,
                "mean_max_ji_top5": None,
            }
        return {
            "n": len(scored),
            "n_ok": sum(1 for r in scored if r.status == "ok"),
            "n_failed": sum(1 for r in scored if r.status in FAILED_STATUSES),
            "mean_pr_auc": float(np.mean([float(r.pr_auc) for r in scored])),
            "mean_auroc": float(np.mean([float(r.auroc) for r in scored])),
            "mean_max_ji_top5": float(np.mean([float(r.max_ji_top5 or 0.0) for r in scored])),
        }

    non_blind = [r for r in records if r.stratum not in ("blind", "rigid_negative")]
    preformed = [r for r in non_blind if r.stratum == "preformed"]
    cryptic = [r for r in non_blind if r.stratum == "cryptic"]
    return {
        "overall": _agg(non_blind),
        "preformed": _agg(preformed),
        "cryptic": _agg(cryptic),
        "n_failed": sum(1 for r in records if r.status in FAILED_STATUSES),
    }


def _report_subset_mean_pr_auc(
    rep: EvaluationRunReport,
    target_ids: list[str] | None = None,
) -> float | None:
    """Return overall mean PR-AUC on ``rep``, recomputed over ``target_ids`` when a subset is supplied."""
    if target_ids is None:
        overall = rep.aggregate_summary.get("overall") if isinstance(rep.aggregate_summary, dict) else None
        pr = overall.get("mean_pr_auc") if isinstance(overall, dict) else None
        return _finite_float(pr)
    target_set = set(target_ids)
    sub_recs = [r for r in rep.records if r.target_id in target_set]
    if not sub_recs:
        return None
    sub_agg = _summarize_subset_records(sub_recs)
    overall = sub_agg.get("overall") if isinstance(sub_agg, dict) else None
    pr = overall.get("mean_pr_auc") if isinstance(overall, dict) else None
    return _finite_float(pr)


def _finite_float(val: Any) -> float | None:
    """Return finite float value, rejecting None, booleans, non-numerics, NaN, and Inf."""
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _strict_int(val: Any) -> int | None:
    """Return strict integer value, rejecting None, booleans, floats, and non-integers."""
    if val is None or isinstance(val, (bool, float)):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _is_complete_run_report(
    rep: EvaluationRunReport,
    *,
    tier: str | None = None,
    mode: str | None = None,
    expected_n: int | None = None,
    target_ids: list[str] | None = None,
    seed: int | None = None,
    beta: float | None = None,
    verify_invariance: bool | None = None,
    expected_tier: str | None = None,
    expected_eval_mode: str | None = None,
    expected_target_ids: list[str] | set[str] | tuple[str, ...] | None = None,
    expected_manifest_sha256: str | None = None,
    expected_harness_version: str | None = HARNESS_VERSION,
    expected_solver_name: str | None = None,
) -> bool:
    """Verify a cached ``EvaluationRunReport`` matches expected tier, mode, cohort, provenance, and run parameters."""
    if tier is not None and rep.tier != tier:
        return False
    if expected_tier is not None and rep.tier != expected_tier:
        return False
    if mode is not None and rep.eval_mode != mode:
        return False
    if expected_eval_mode is not None and rep.eval_mode != expected_eval_mode:
        return False
    if seed is not None:
        rep_seed = _strict_int(rep.seed)
        exp_seed = _strict_int(seed)
        if rep_seed is None or exp_seed is None or rep_seed != exp_seed:
            return False
    if beta is not None:
        rep_beta = _finite_float(rep.beta)
        exp_beta = _finite_float(beta)
        if rep_beta is None or exp_beta is None or abs(rep_beta - exp_beta) > 1e-9:
            return False
    if expected_manifest_sha256 is not None and rep.manifest_sha256 != expected_manifest_sha256:
        return False
    if expected_harness_version is not None and rep.harness_version != expected_harness_version:
        return False
    if expected_solver_name is not None and rep.solver_metadata.solver_name != expected_solver_name:
        return False
    if (
        _contains_nonfinite_float(rep.aggregate_summary)
        or _contains_nonfinite_float(rep.invariance_check)
        or _contains_nonfinite_float(rep.covariate_breakdowns)
    ):
        return False
    inv_parity = _report_invariance_parity(rep)
    if inv_parity is None:
        return False
    if verify_invariance is True and inv_parity is not True:
        return False
    if verify_invariance is False and inv_parity is not False:
        return False

    rec_ids = [r.target_id for r in rep.records]
    if target_ids is not None:
        if len(rec_ids) != len(target_ids) or rep.n_targets_total != len(target_ids) or rec_ids != list(target_ids):
            return False
    elif expected_n is not None:
        if len(rec_ids) != expected_n or len(set(rec_ids)) != expected_n or rep.n_targets_total != expected_n:
            return False
    if expected_target_ids is not None:
        want_set = set(expected_target_ids)
        if (
            len(rec_ids) != len(want_set)
            or len(set(rec_ids)) != len(want_set)
            or rep.n_targets_total != len(want_set)
            or set(rec_ids) != want_set
        ):
            return False
    return True


def _report_invariance_parity(rep: EvaluationRunReport) -> bool | None:
    """Return True if invariance_check strictly passed, False if None, or None if failed/malformed."""
    inv = rep.invariance_check
    if inv is None:
        return False
    if not isinstance(inv, dict) or type(inv.get("passed")) is not bool or inv["passed"] is not True:
        return None
    drift = _finite_float(inv.get("max_abs_score_drift"))
    if drift is None or drift < 0.0:
        return None
    inv_mode = inv.get("invariance_mode")
    if inv_mode is None:
        inv_mode = rep.solver_metadata.invariance_mode
    raw_tol = inv.get("tolerance")
    tol: float | None = None
    if raw_tol is not None:
        tol = _finite_float(raw_tol)
        if tol is None or tol < 0.0 or drift > tol:
            return None
    elif inv_mode != "hardware_two_stage" and drift > 1e-6:
        return None
    if "max_abs_cmat_drift" in inv and inv["max_abs_cmat_drift"] is not None:
        c_drift = _finite_float(inv["max_abs_cmat_drift"])
        if c_drift is None or c_drift < 0.0:
            return None
        if tol is not None:
            if c_drift > tol:
                return None
        elif inv_mode != "hardware_two_stage" and c_drift > 1e-6:
            return None
    if "per_target" in inv and inv["per_target"] is not None:
        per_target = inv["per_target"]
        if not isinstance(per_target, list) or not per_target:
            return None
        for entry in per_target:
            if not isinstance(entry, dict) or type(entry.get("passed")) is not bool or entry["passed"] is not True:
                return None
            if "max_abs_score_drift" in entry:
                e_drift = _finite_float(entry.get("max_abs_score_drift"))
                if e_drift is None or e_drift < 0.0:
                    return None
                e_mode = entry.get("invariance_mode") or inv_mode
                e_tol_raw = entry.get("tolerance") if "tolerance" in entry else raw_tol
                if e_tol_raw is not None:
                    e_tol = _finite_float(e_tol_raw)
                    if e_tol is None or e_tol < 0.0 or e_drift > e_tol:
                        return None
                elif e_mode != "hardware_two_stage" and e_drift > 1e-6:
                    return None
    return True


def _bundle_provenance_matches(
    existing: dict[str, Any],
    *,
    eval_mode: str | None = None,
    seed: int | None = None,
    beta: float | None = None,
    manifest_sha256: str | None = None,
    harness_version: str | None = HARNESS_VERSION,
    positive_manifest_sha256: str | None = None,
    n_spatial_permutations: int | None = None,
    invariance_verified: bool | None = None,
) -> bool:
    """Return True iff an on-disk aggregate/bundle dict matches all specified provenance keys."""
    if eval_mode is not None and existing.get("eval_mode") != eval_mode:
        return False
    if seed is not None:
        ex_seed = _strict_int(existing.get("seed"))
        exp_seed = _strict_int(seed)
        if ex_seed is None or exp_seed is None or ex_seed != exp_seed:
            return False
    if beta is not None:
        ex_beta = _finite_float(existing.get("beta"))
        exp_beta = _finite_float(beta)
        if ex_beta is None or exp_beta is None or abs(ex_beta - exp_beta) > 1e-9:
            return False
    if manifest_sha256 is not None:
        ex_sha = existing.get("manifest_sha256")
        if ex_sha is None or str(ex_sha) != str(manifest_sha256):
            return False
    if harness_version is not None:
        ex_hv = existing.get("harness_version")
        if ex_hv is None or str(ex_hv) != str(harness_version):
            return False
    if positive_manifest_sha256 is not None:
        ex_pos_sha = existing.get("positive_manifest_sha256")
        if ex_pos_sha is None or str(ex_pos_sha) != str(positive_manifest_sha256):
            return False
    if n_spatial_permutations is not None:
        ex_nperm = _strict_int(existing.get("n_spatial_permutations"))
        exp_nperm = _strict_int(n_spatial_permutations)
        if ex_nperm is None or exp_nperm is None or ex_nperm != exp_nperm:
            return False
    if invariance_verified is not None:
        ex_inv = existing.get("invariance_verified")
        if type(ex_inv) is not bool or ex_inv is not invariance_verified:
            return False
    return True


def _load_verified_run_report(
    path: Path,
    *,
    expected_tier: str,
    expected_eval_mode: str,
    expected_seed: int,
    expected_beta: float,
    expected_manifest_sha256: str,
    expected_harness_version: str | None = HARNESS_VERSION,
    expected_solver_name: str | None = None,
    expected_target_ids: list[str] | set[str] | tuple[str, ...] | None = None,
    required_target_ids: list[str] | set[str] | tuple[str, ...] | None = None,
    expected_invariance_passed: bool | None = None,
    warn_tag: str | None = None,
    warn_label: str = "report",
) -> EvaluationRunReport | None:
    """Safely load and strictly verify an ``EvaluationRunReport`` against full provenance & cohort invariants."""
    if not path.exists():
        return None
    try:
        rep = _load_strict_model_json(path, EvaluationRunReport)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        if warn_tag is not None:
            who = f" for {expected_solver_name}" if expected_solver_name else ""
            print(
                f"[WARN:{warn_tag}] Skipping unreadable {warn_label}{who} ({path}): {exc}",
                file=sys.stderr,
            )
        return None

    reasons: list[str] = []
    if rep.tier != expected_tier:
        reasons.append(f"tier={rep.tier!r}!={expected_tier!r}")
    if rep.eval_mode != expected_eval_mode:
        reasons.append(f"eval_mode={rep.eval_mode!r}!={expected_eval_mode!r}")
    rep_seed = _strict_int(rep.seed)
    exp_seed = _strict_int(expected_seed)
    if rep_seed is None or exp_seed is None or rep_seed != exp_seed:
        reasons.append(f"seed={rep.seed!r}!={expected_seed!r}")
    rep_beta = _finite_float(rep.beta)
    exp_beta = _finite_float(expected_beta)
    if rep_beta is None or exp_beta is None or abs(rep_beta - exp_beta) > 1e-9:
        reasons.append(f"beta={rep.beta!r}!={expected_beta!r}")
    if rep.manifest_sha256 != expected_manifest_sha256:
        reasons.append(f"manifest_sha256={rep.manifest_sha256[:12]}!={expected_manifest_sha256[:12]}")
    if expected_harness_version is not None and rep.harness_version != expected_harness_version:
        reasons.append(f"harness_version={rep.harness_version!r}!={expected_harness_version!r}")
    if expected_solver_name is not None and rep.solver_metadata.solver_name != expected_solver_name:
        reasons.append(f"solver_name={rep.solver_metadata.solver_name!r}!={expected_solver_name!r}")

    rec_ids = [r.target_id for r in rep.records]
    if expected_target_ids is not None:
        want_set = set(expected_target_ids)
        if (
            len(rec_ids) != len(want_set)
            or len(set(rec_ids)) != len(want_set)
            or rep.n_targets_total != len(want_set)
            or set(rec_ids) != want_set
        ):
            reasons.append(f"targets(n={len(rec_ids)},total={rep.n_targets_total})!=expected({len(want_set)})")
    if required_target_ids is not None:
        req_set = set(required_target_ids)
        if len(rec_ids) != len(set(rec_ids)) or not req_set.issubset(set(rec_ids)):
            reasons.append(f"missing_required_targets(n={len(rec_ids)},req={len(req_set)})")

    inv_p = _report_invariance_parity(rep)
    if inv_p is None:
        reasons.append("invariance_check_failed_or_malformed")
    elif expected_invariance_passed is not None and inv_p != expected_invariance_passed:
        reasons.append(f"invariance={inv_p}!={expected_invariance_passed}")

    if reasons:
        if warn_tag is not None:
            who = f" for {expected_solver_name}" if expected_solver_name else ""
            print(
                f"[WARN:{warn_tag}] Skipping mismatched {warn_label}{who} ({path}): {', '.join(reasons)}.",
                file=sys.stderr,
            )
        return None
    return rep


def _load_verified_aggregate(
    path: Path,
    *,
    expected_eval_mode: str | None = None,
    expected_seed: int | None = None,
    expected_beta: float | None = None,
    expected_manifest_sha256: str | None = None,
    expected_harness_version: str | None = HARNESS_VERSION,
    expected_positive_manifest_sha256: str | None = None,
    expected_n_spatial_permutations: int | None = None,
    expected_invariance_verified: bool | None = None,
    expected_n_targets: int | None = None,
    warn_tag: str | None = None,
) -> dict[str, Any] | None:
    """Safely load and verify an aggregate/bundle JSON, rejecting corrupt, subset, or provenance-mismatched files."""
    if not path.exists():
        return None
    try:
        data = _loads_strict_json(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        if warn_tag is not None:
            print(
                f"[WARN:{warn_tag}] Skipping unreadable aggregate ({path}): {exc}",
                file=sys.stderr,
            )
        return None
    if not isinstance(data, dict):
        if warn_tag is not None:
            print(
                f"[WARN:{warn_tag}] Skipping non-object aggregate ({path}).",
                file=sys.stderr,
            )
        return None
    if data.get("target_subset_applied"):
        if warn_tag is not None:
            print(
                f"[WARN:{warn_tag}] Skipping subset-tagged aggregate ({path}).",
                file=sys.stderr,
            )
        return None
    if not _bundle_provenance_matches(
        data,
        eval_mode=expected_eval_mode,
        seed=expected_seed,
        beta=expected_beta,
        manifest_sha256=expected_manifest_sha256,
        harness_version=expected_harness_version,
        positive_manifest_sha256=expected_positive_manifest_sha256,
        n_spatial_permutations=expected_n_spatial_permutations,
        invariance_verified=expected_invariance_verified,
    ):
        if warn_tag is not None:
            extra_perm = (
                f", n_perm={data.get('n_spatial_permutations')!r}"
                if expected_n_spatial_permutations is not None
                else ""
            )
            extra_inv = f", inv={data.get('invariance_verified')!r}" if expected_invariance_verified is not None else ""
            print(
                f"[WARN:{warn_tag}] Skipping provenance-mismatched aggregate ({path}): "
                f"got (eval_mode={data.get('eval_mode')!r}, seed={data.get('seed')!r}, "
                f"beta={data.get('beta')!r}, hv={data.get('harness_version')!r}, "
                f"sha={str(data.get('manifest_sha256') or '')[:12]}{extra_perm}{extra_inv}).",
                file=sys.stderr,
            )
        return None
    if expected_n_targets is not None:
        got_n = _strict_int(data.get("n_targets"))
        if got_n != int(expected_n_targets):
            if warn_tag is not None:
                print(
                    f"[WARN:{warn_tag}] Skipping aggregate with n_targets={data.get('n_targets')!r} "
                    f"!= expected {expected_n_targets} ({path}).",
                    file=sys.stderr,
                )
            return None
    return data


def _infer_paradigm_classical_leader(
    p_comp: dict[str, Any],
    *,
    fallback_leader: Any = None,
) -> Any:
    """Resolve per-paradigm ``classical_leader`` from explicit field, embedded ``baseline_solver``, or top-level fallback."""
    explicit = p_comp.get("classical_leader")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    for key in (
        "vs_classical_leader_full",
        "track_b_vs_classical_leader",
        "vs_classical_leader_zero_leakage",
    ):
        blk = p_comp.get(key)
        if isinstance(blk, dict):
            base_solver = blk.get("baseline_solver")
            if isinstance(base_solver, str) and base_solver.strip():
                return base_solver.strip()
            comps = blk.get("comparisons")
            if isinstance(comps, list) and comps and isinstance(comps[0], dict):
                bname = comps[0].get("baseline_name")
                if isinstance(bname, str) and bname.strip():
                    return bname.strip()
    # Also check nested schema v4.0.0 families wrapper when present.
    families_blk = p_comp.get("families")
    if isinstance(families_blk, dict):
        for key in ("vs_classical_leader_full", "track_b_vs_classical_leader"):
            blk = families_blk.get(key)
            if isinstance(blk, dict):
                base_solver = blk.get("baseline_solver")
                if isinstance(base_solver, str) and base_solver.strip():
                    return base_solver.strip()
                comps = blk.get("comparisons")
                if isinstance(comps, list) and comps and isinstance(comps[0], dict):
                    bname = comps[0].get("baseline_name")
                    if isinstance(bname, str) and bname.strip():
                        return bname.strip()
    for zl_key in ("zero_leakage_l2_l3", "zero_leakage_strict_l0"):
        rows = p_comp.get(zl_key)
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("vs_classical_leader"), dict):
                    bname = row["vs_classical_leader"].get("baseline_name")
                    if isinstance(bname, str) and bname.strip():
                        return bname.strip()
    if "classical_leader" in p_comp:
        return p_comp["classical_leader"]
    return fallback_leader


def validate_classical_leader(classical_leader: str | None) -> str | None:
    """Validate optional ``--classical-leader`` override strictly to active unseeded Track B Pure Classical solvers."""
    if classical_leader is None:
        return None
    cleaned = classical_leader.strip()
    if not cleaned:
        raise ValueError("--classical-leader must be a non-empty solver name.")
    all_known = set(list_solvers(include_sanity=True, include_ablations=True))
    if cleaned not in all_known:
        raise ValueError(f"Unknown --classical-leader solver: {cleaned!r}")
    spec = get_solver_spec(cleaned, include_ablations=True)
    if spec.is_ablation or is_ablation_solver(cleaned):
        raise ValueError(
            f"Invalid --classical-leader {cleaned!r}: quarantined ablation solvers cannot be classical leader."
        )
    if spec.taxonomy_group != "classical" or spec.track != "B":
        raise ValueError(
            f"Invalid --classical-leader {cleaned!r}: must be an active Track B Pure Classical solver "
            f"(got taxonomy_group={spec.taxonomy_group!r}, track={spec.track!r})."
        )
    meta = SolverMetadata.model_validate(spec.load()().metadata)
    if meta.uses_orthosteric_seed or meta.uses_external_ml:
        raise ValueError(
            f"Invalid --classical-leader {cleaned!r}: must be an unseeded Pure Classical solver "
            f"(got uses_orthosteric_seed={meta.uses_orthosteric_seed}, uses_external_ml={meta.uses_external_ml})."
        )
    return cleaned


def _unseeded_champion_solvers(
    paradigm: str,
    *,
    tracks: tuple[str, ...] = ("A", "B", "C"),
) -> set[str]:
    """Return active unseeded solvers in ``tracks`` eligible as champions for ``paradigm``."""
    pdir = paradigm_dir_name(paradigm)
    allowed: set[str] = set()
    for sname in solvers_for_paradigm(pdir, include_sanity=False, include_ablations=False):
        try:
            spec = get_solver_spec(sname, include_ablations=True)
        except KeyError:
            continue
        if spec.is_ablation or is_ablation_solver(sname) or spec.track not in tracks:
            continue
        if paradigm_dir_name(spec.taxonomy_group) != pdir:
            continue
        meta = SolverMetadata.model_validate(spec.load()().metadata)
        if meta.track in tracks and not meta.uses_orthosteric_seed and paradigm_dir_name(meta.taxonomy_group) == pdir:
            allowed.add(sname)
    for sname, binding in _external_bindings_for_paradigm(pdir).items():
        if binding.taxonomy_group == "sanity_control":
            continue
        meta = binding.metadata
        if meta.track in tracks and not meta.uses_orthosteric_seed and paradigm_dir_name(meta.taxonomy_group) == pdir:
            allowed.add(sname)
    return allowed


def _unseeded_classical_track_b_solvers() -> set[str]:
    """Return active unseeded Track B Pure Classical solvers eligible as ``classical_leader``."""
    eligible: set[str] = set()
    for sname in list_solvers("classical", track="B", include_ablations=False):
        try:
            validate_classical_leader(sname)
            eligible.add(sname)
        except ValueError:
            continue
    return eligible


def _has_matching_subset_reports(
    output_dir: Path,
    pdir: str,
    *,
    mode: str = "full",
    tier: AllowedEvalTier = LOCKED_TIER,
    target_ids: list[str],
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    manifest_sha256: str | None = None,
    harness_version: str | None = HARNESS_VERSION,
    expected_invariance_passed: bool | None = None,
    include_sanity: bool = False,
    include_ablations: bool = False,
    allowed_solvers: list[str] | set[str] | tuple[str, ...] | None = None,
    extra_solvers: list[str] | set[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return True iff ``<output_dir>/<pdir>/{runs|kinase}/subsets/`` holds any provenance-verified allowed solver report matching ``target_ids``."""
    sub_dir = output_dir / pdir / ("kinase" if tier == AUX_KINASE_TIER else "runs") / "subsets"
    if not sub_dir.is_dir():
        return False
    external_for_pdir = set(_external_bindings_for_paradigm(pdir))
    registered_all = set(solvers_for_paradigm(pdir, include_sanity=True, include_ablations=True)) | external_for_pdir
    if allowed_solvers is not None:
        effective_allowed = set(allowed_solvers) & registered_all
    else:
        effective_allowed = set(
            solvers_for_paradigm(
                pdir,
                include_sanity=include_sanity,
                include_ablations=include_ablations,
            )
        )
        if extra_solvers:
            effective_allowed |= set(extra_solvers) & registered_all
    if not effective_allowed:
        return False
    eff_sha = manifest_sha256 if manifest_sha256 is not None else _load_and_verify_tier_manifest(REPO_ROOT, tier)[1]
    suffix = f"_aux_kinase_{mode}.json" if tier == AUX_KINASE_TIER else f"_tier1_{mode}.json"
    for p in sorted(sub_dir.glob(f"*{suffix}")):
        fname_solver = p.name[: -len(suffix)] if p.name.endswith(suffix) else None
        if fname_solver not in effective_allowed:
            continue
        rep = _load_verified_run_report(
            p,
            expected_tier=tier,
            expected_eval_mode=mode,
            expected_seed=seed,
            expected_beta=beta,
            expected_manifest_sha256=eff_sha,
            expected_harness_version=harness_version,
            expected_solver_name=fname_solver,
            expected_target_ids=target_ids,
            expected_invariance_passed=expected_invariance_passed,
        )
        if rep is not None and _report_invariance_parity(rep) is not None:
            return True
    return False


def _resolve_verified_run_report(
    output_dir: Path,
    solver_name: str,
    mode: str = "full",
    *,
    tier: AllowedEvalTier = LOCKED_TIER,
    target_ids: list[str] | None = None,
    subsets_only: bool = False,
    full_only: bool = False,
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    manifest_sha256: str | None = None,
    harness_version: str | None = HARNESS_VERSION,
    expected_target_ids: list[str] | set[str] | tuple[str, ...] | None = None,
    expected_invariance_passed: bool | None = None,
    warn_tag: str | None = None,
    warn_label: str = "report",
) -> tuple[Path, EvaluationRunReport] | tuple[None, None]:
    """Resolve and strictly verify the active run report for ``solver_name`` under full provenance."""
    eff_sha = manifest_sha256 if manifest_sha256 is not None else _load_and_verify_tier_manifest(REPO_ROOT, tier)[1]
    canon_expected_ids = expected_target_ids
    if canon_expected_ids is None:
        canon_manifest, _, _ = _load_and_verify_tier_manifest(REPO_ROOT, tier)
        canon_expected_ids = [e.target_id for e in canon_manifest.entries]

    if target_ids is None:
        canon = run_report_path(output_dir, solver_name, mode, tier=tier)
        rep = _load_verified_run_report(
            canon,
            expected_tier=tier,
            expected_eval_mode=mode,
            expected_seed=seed,
            expected_beta=beta,
            expected_manifest_sha256=eff_sha,
            expected_harness_version=harness_version,
            expected_solver_name=solver_name,
            expected_target_ids=canon_expected_ids,
            expected_invariance_passed=expected_invariance_passed,
            warn_tag=warn_tag,
            warn_label=warn_label,
        )
        return (canon, rep) if rep is not None else (None, None)

    if not full_only:
        sub = subset_run_report_path(output_dir, solver_name, mode, tier=tier)
        rep = _load_verified_run_report(
            sub,
            expected_tier=tier,
            expected_eval_mode=mode,
            expected_seed=seed,
            expected_beta=beta,
            expected_manifest_sha256=eff_sha,
            expected_harness_version=harness_version,
            expected_solver_name=solver_name,
            expected_target_ids=target_ids,
            expected_invariance_passed=expected_invariance_passed,
            warn_tag=warn_tag,
            warn_label=warn_label,
        )
        if rep is not None:
            return sub, rep
        if subsets_only:
            return None, None

    canon = run_report_path(output_dir, solver_name, mode, tier=tier)
    rep = _load_verified_run_report(
        canon,
        expected_tier=tier,
        expected_eval_mode=mode,
        expected_seed=seed,
        expected_beta=beta,
        expected_manifest_sha256=eff_sha,
        expected_harness_version=harness_version,
        expected_solver_name=solver_name,
        expected_target_ids=canon_expected_ids,
        required_target_ids=target_ids,
        expected_invariance_passed=expected_invariance_passed,
        warn_tag=warn_tag,
        warn_label=warn_label,
    )
    return (canon, rep) if rep is not None else (None, None)


def _is_complete_specificity_report(
    rep: SpecificityReport,
    *,
    expected_n_pos: int,
    expected_n_neg: int,
    pos_target_ids: list[str] | None = None,
    neg_target_ids: list[str] | None = None,
    expected_pos_target_ids: list[str] | set[str] | tuple[str, ...] | None = None,
    expected_neg_target_ids: list[str] | set[str] | tuple[str, ...] | None = None,
    seed: int | None = None,
    beta: float | None = None,
    n_spatial_permutations: int | None = None,
    expected_positive_tier: str | None = LOCKED_TIER,
    expected_negative_tier: str | None = RIGID_NEG_TIER,
    expected_solver_name: str | None = None,
    expected_positive_manifest_sha256: str | None = None,
    expected_negative_manifest_sha256: str | None = None,
    expected_harness_version: str | None = HARNESS_VERSION,
) -> bool:
    """Verify a cached ``SpecificityReport`` matches expected cohorts, target IDs, tiers, provenance, and calibration parameters."""
    if expected_positive_tier is not None and rep.positive_tier != expected_positive_tier:
        return False
    if expected_negative_tier is not None and rep.negative_tier != expected_negative_tier:
        return False
    if expected_solver_name is not None and rep.solver_metadata.solver_name != expected_solver_name:
        return False
    if (
        expected_positive_manifest_sha256 is not None
        and rep.positive_manifest_sha256 != expected_positive_manifest_sha256
    ):
        return False
    if (
        expected_negative_manifest_sha256 is not None
        and rep.negative_manifest_sha256 != expected_negative_manifest_sha256
    ):
        return False
    if expected_harness_version is not None and rep.harness_version != expected_harness_version:
        return False
    if seed is not None:
        rep_seed = _strict_int(rep.seed)
        exp_seed = _strict_int(seed)
        if rep_seed is None or exp_seed is None or rep_seed != exp_seed:
            return False
    if beta is not None:
        rep_beta = _finite_float(rep.beta)
        exp_beta = _finite_float(beta)
        if rep_beta is None or exp_beta is None or abs(rep_beta - exp_beta) > 1e-9:
            return False
    if n_spatial_permutations is not None:
        rep_nperm = _strict_int(rep.n_spatial_permutations)
        exp_nperm = _strict_int(n_spatial_permutations)
        if rep_nperm is None or exp_nperm is None or rep_nperm != exp_nperm:
            return False

    want_pos = len(pos_target_ids) if pos_target_ids is not None else expected_n_pos
    want_neg = len(neg_target_ids) if neg_target_ids is not None else expected_n_neg
    if rep.n_positive_total != want_pos or rep.n_negative_total != want_neg:
        return False

    # Never accept empty positive_records/negative_records when cohort size > 0.
    pos_rec_ids = [r.target_id for r in rep.positive_records]
    if len(pos_rec_ids) != want_pos or len(set(pos_rec_ids)) != want_pos:
        return False
    if pos_target_ids is not None and pos_rec_ids != list(pos_target_ids):
        return False
    if expected_pos_target_ids is not None:
        want_pos_set = set(expected_pos_target_ids)
        if len(pos_rec_ids) != len(want_pos_set) or set(pos_rec_ids) != want_pos_set:
            return False

    is_seeded_na = rep.status == "not_applicable_seed_required"
    if _contains_nonfinite_float(rep.pseudo_seed_diagnostic):
        return False
    if isinstance(rep.pseudo_seed_diagnostic, dict):
        psd_neg = rep.pseudo_seed_diagnostic.get("n_negative_total")
        if psd_neg is not None and _strict_int(psd_neg) != want_neg:
            return False

    if is_seeded_na:
        if not isinstance(rep.pseudo_seed_diagnostic, dict) or not isinstance(
            rep.pseudo_seed_diagnostic.get("negative_records"), list
        ):
            return False
        raw_psd_recs = rep.pseudo_seed_diagnostic["negative_records"]
        neg_rec_ids = [
            r.get("target_id") for r in raw_psd_recs if isinstance(r, dict) and isinstance(r.get("target_id"), str)
        ]
        if len(raw_psd_recs) != want_neg or len(neg_rec_ids) != want_neg or len(set(neg_rec_ids)) != want_neg:
            return False
    else:
        neg_rec_ids = [r.target_id for r in rep.negative_records]
        if len(neg_rec_ids) != want_neg or len(set(neg_rec_ids)) != want_neg:
            return False

    if neg_target_ids is not None and neg_rec_ids != list(neg_target_ids):
        return False
    if expected_neg_target_ids is not None:
        want_neg_set = set(expected_neg_target_ids)
        if len(neg_rec_ids) != len(want_neg_set) or set(neg_rec_ids) != want_neg_set:
            return False
    return True


def detect_classical_leader(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    mode: str = "full",
    target_ids: list[str] | None = None,
    subsets_only: bool = False,
    full_only: bool = False,
    seed: int | None = None,
    beta: float | None = None,
    manifest_sha256: str | None = None,
    harness_version: str | None = None,
    expected_invariance_passed: bool | None = None,
) -> str:
    """Auto-detect the unseeded Track B Pure Classical #1 leader by mean PR-AUC.

    Scans provenance-verified raw reports under ``<output_dir>/classical/runs/*_tier1_<mode>.json``
    (or matching subset reports under ``classical/runs/subsets/`` first when ``target_ids`` is
    provided, without mixing stale full-cohort runs with fresh subset runs) with
    ``taxonomy_group == "classical"`` and ``not uses_orthosteric_seed`` first so fresh
    evaluation runs (and ``--mode`` selection) are never shadowed by a stale summary in
    ``results_dir`` and ``vs_classical_leader`` comparisons remain seed-regime comparable across
    unseeded paradigms. When ``target_ids`` is provided, recomputes subset mean PR-AUC directly
    from raw per-target records so excluded targets never bias leader selection. Falls back to
    ``results_dir/classical_tier1_summary.json`` only when ``target_ids`` is ``None`` and BOTH
    the summary provenance AND the underlying raw run report pass strict verification.
    """
    eff_seed = DEFAULT_SEED if seed is None else int(seed)
    eff_beta = DEFAULT_BETA if beta is None else float(beta)
    t1_manifest, loaded_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    full_tier1_ids = [e.target_id for e in t1_manifest.entries]
    eff_sha = manifest_sha256 if manifest_sha256 is not None else loaded_sha
    eff_hv = HARNESS_VERSION if harness_version is None else harness_version

    eligible_classical_leaders = _unseeded_classical_track_b_solvers()
    classical_runs_dir = output_dir / "classical" / "runs"
    classical_subsets_dir = classical_runs_dir / "subsets"
    use_subset_dir = (
        target_ids is not None
        and not full_only
        and (
            subsets_only
            or _has_matching_subset_reports(
                output_dir,
                "classical",
                mode=mode,
                tier=LOCKED_TIER,
                target_ids=target_ids,
                seed=eff_seed,
                beta=eff_beta,
                manifest_sha256=eff_sha,
                harness_version=eff_hv,
                expected_invariance_passed=expected_invariance_passed,
                allowed_solvers=eligible_classical_leaders,
            )
        )
    )
    scan_dir = classical_subsets_dir if use_subset_dir else classical_runs_dir
    suffix = f"_tier1_{mode}.json"
    best_name: str | None = None
    best_pr = -1.0
    if scan_dir.is_dir():
        for p in sorted(scan_dir.glob(f"*{suffix}")):
            fname_solver = p.name[: -len(suffix)] if p.name.endswith(suffix) else None
            if fname_solver not in eligible_classical_leaders:
                continue
            rep = _load_verified_run_report(
                p,
                expected_tier=LOCKED_TIER,
                expected_eval_mode=mode,
                expected_seed=eff_seed,
                expected_beta=eff_beta,
                expected_manifest_sha256=eff_sha,
                expected_harness_version=eff_hv,
                expected_solver_name=fname_solver,
                expected_target_ids=target_ids if use_subset_dir else full_tier1_ids,
                required_target_ids=target_ids if (target_ids is not None and not use_subset_dir) else None,
                expected_invariance_passed=expected_invariance_passed,
            )
            if rep is None or _report_invariance_parity(rep) is None:
                continue
            meta = rep.solver_metadata
            if (
                meta.solver_name in eligible_classical_leaders
                and meta.track == "B"
                and meta.taxonomy_group == "classical"
                and not meta.uses_external_ml
                and not meta.uses_orthosteric_seed
                and meta.solver_name not in {"random_noise", "naive_proximity"}
                and not is_ablation_solver(meta.solver_name)
            ):
                pr = _report_subset_mean_pr_auc(rep, target_ids)
                if pr is not None and pr > best_pr:
                    best_pr = pr
                    best_name = meta.solver_name
    if best_name:
        return best_name

    summary_path = results_dir / "classical_tier1_summary.json"
    if target_ids is None and summary_path.exists():
        data = _load_verified_aggregate(
            summary_path,
            expected_eval_mode=mode,
            expected_seed=eff_seed,
            expected_beta=eff_beta,
            expected_manifest_sha256=eff_sha,
            expected_harness_version=eff_hv,
        )
        if data is not None:
            solvers_field = data.get("solvers", {})
            rows = (
                [{"solver_name": k, **v} for k, v in solvers_field.items() if isinstance(v, dict)]
                if isinstance(solvers_field, dict)
                else [r for r in solvers_field if isinstance(r, dict)]
                if isinstance(solvers_field, list)
                else []
            )
            candidates: list[tuple[float, str]] = []
            for row in rows:
                sname = str(row.get("solver_name", ""))
                if not sname or sname not in eligible_classical_leaders:
                    continue
                row_meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                tax = row.get("taxonomy_group") or row_meta.get("taxonomy_group")
                track = row.get("track") or row_meta.get("track")
                uses_ml = bool(row.get("uses_external_ml") or row_meta.get("uses_external_ml"))
                uses_seed = bool(row.get("uses_orthosteric_seed") or row_meta.get("uses_orthosteric_seed"))
                if (
                    track == "B"
                    and tax in {"classical", "classical_physics"}
                    and not uses_ml
                    and not uses_seed
                    and sname not in {"random_noise", "naive_proximity"}
                    and not is_ablation_solver(sname)
                ):
                    pr = row.get("mean_pr_auc")
                    if pr is None and isinstance(row.get("overall"), dict):
                        pr = row["overall"].get("mean_pr_auc")
                    pr_f = _finite_float(pr)
                    if pr_f is not None:
                        candidates.append((pr_f, sname))
            for _, cand_name in sorted(candidates, key=lambda kv: kv[0], reverse=True):
                try:
                    raw_path = run_report_path(output_dir, cand_name, mode)
                except KeyError:
                    continue
                raw_rep = _load_verified_run_report(
                    raw_path,
                    expected_tier=LOCKED_TIER,
                    expected_eval_mode=mode,
                    expected_seed=eff_seed,
                    expected_beta=eff_beta,
                    expected_manifest_sha256=eff_sha,
                    expected_harness_version=eff_hv,
                    expected_solver_name=cand_name,
                    expected_target_ids=full_tier1_ids,
                    expected_invariance_passed=expected_invariance_passed,
                )
                if (
                    raw_rep is None
                    or _report_invariance_parity(raw_rep) is None
                    or _report_subset_mean_pr_auc(raw_rep) is None
                ):
                    continue
                rmeta = raw_rep.solver_metadata
                if (
                    rmeta.track == "B"
                    and rmeta.taxonomy_group == "classical"
                    and not rmeta.uses_external_ml
                    and not rmeta.uses_orthosteric_seed
                ):
                    return cand_name

    raise FileNotFoundError(
        f"Could not detect unseeded Track B Pure Classical #1 leader in {classical_runs_dir} or {summary_path}"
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
    """Invoke ``run_solver_with_watchdog`` with exact ``evalpipe.runner`` exception mapping.

    Harness-measured ``elapsed_sec`` is strictly non-overridable by ``SolverOutput.runtime_sec``
    (Protocol v3.5).
    """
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


def _score_degraded_target(
    entry: Any,
    structure: Any,
    output: SolverOutput | None,
    *,
    error_message: str | None,
    failure_status: TargetFailureStatus = "failed_crash",
    elapsed_runtime_sec: float = 0.0,
) -> TargetEvalRecord:
    """Score one degraded R2/R3 target output using public ``evalpipe`` projection and metric APIs."""
    is_blind = entry.stratum in ("blind", "rigid_negative") or len(entry.allosteric_residues) == 0
    allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
    allo_set = set(allo_keys)
    secondary_set = set(entry.known_secondary_allosteric_residues) - allo_set
    secondary_keys = sorted(secondary_set)
    secondary_mask = np.asarray([r.key in secondary_set for r in structure.residues], dtype=bool)
    ortho_idx = [structure.key_to_idx[k] for k in entry.orthosteric_residues if k in structure.key_to_idx]

    ortho_only_distal_mask, _, _ = build_surface_and_distal_mask(
        structure.ca_coords,
        structure.heavy_atoms_by_idx,
        structure.rsasa_array,
        structure.ca_neighbors_10a_array,
        ortho_idx,
    )
    eval_distal_mask = ortho_only_distal_mask & (~secondary_mask)
    n_distal_eligible = int(np.sum(eval_distal_mask))
    labels_all = np.asarray([1 if r.key in allo_set else 0 for r in structure.residues], dtype=int)
    n_allo_distal = int(np.sum(labels_all[eval_distal_mask])) if not is_blind else 0

    aligned_scores: np.ndarray | None = None
    runtime_sec = max(0.0, float(elapsed_runtime_sec))
    if output is not None and error_message is None:
        try:
            validated_out = SolverOutput.model_validate(output)
            aligned_scores, _ = align_solver_output(structure, validated_out)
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
            pr_auc=None if is_blind else 0.0,
            auroc=None if is_blind else 0.5,
            max_ji_top5=None if is_blind else 0.0,
            n_distal_eligible=n_distal_eligible,
            n_allosteric_distal=n_allo_distal,
        )

    proj = project_cleaned_structure(
        structure,
        aligned_scores,
        ortho_keys=entry.orthosteric_residues,
        exclude_keys=secondary_keys,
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
            n_distal_eligible=n_distal_eligible,
            n_allosteric_distal=0,
        )

    dmask = np.asarray(proj.distal_mask, dtype=bool) & (~secondary_mask)
    distal_scores = np.asarray(proj.per_residue_scores, dtype=np.float64)[dmask]
    distal_labels = labels_all[dmask]
    pr_auc = compute_pr_auc(distal_scores, distal_labels)
    auroc = compute_auroc(distal_scores, distal_labels)
    ca_coords_by_key = {r.key: structure.ca_coords[i] for i, r in enumerate(structure.residues)}
    hits = evaluate_top5_hits(
        proj.sites,
        allo_keys,
        true_sites=entry.allosteric_sites,
        ca_coords_by_key=ca_coords_by_key,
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
        pr_auc=float(pr_auc),
        auroc=float(auroc),
        max_ji_top5=float(hits["max_ji_top5"]),
        n_distal_eligible=n_distal_eligible,
        n_allosteric_distal=n_allo_distal,
    )


def run_full_evaluations(
    solver_names: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tier: AllowedEvalTier = LOCKED_TIER,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = True,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Run ``evalpipe`` evaluation across the selected solvers on ``tier1_dev`` or ``aux_kinase_allostery``."""
    with _scoped_external_solvers(_external_tokens_from_solver_list(solver_names)):
        return _run_full_evaluations_scoped(
            solver_names,
            output_dir=output_dir,
            tier=tier,
            target_ids=target_ids,
            mode=mode,
            seed=seed,
            beta=beta,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            verify_invariance=verify_invariance,
            skip_existing=skip_existing,
        )


def _run_full_evaluations_scoped(
    solver_names: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tier: AllowedEvalTier = LOCKED_TIER,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = True,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Inner evaluation loop executed under scoped external solver bindings."""
    if tier not in ALLOWED_EVAL_TIERS:
        raise ValueError(f"Holdout guard: tier {tier!r} is forbidden; allowed: {ALLOWED_EVAL_TIERS}")
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, tier)
    manifest_target_ids = [e.target_id for e in manifest.entries]
    expected_n = len(manifest_target_ids)
    is_subset = target_ids is not None
    summaries: list[dict[str, Any]] = []
    for raw_solver in solver_names:
        solver_name = _normalize_solver_token(raw_solver)
        spec = solver_spec_string(solver_name)
        rep_path = (
            subset_run_report_path(output_dir, solver_name, mode, tier=tier)
            if is_subset
            else run_report_path(output_dir, solver_name, mode, tier=tier)
        )
        rep_path.parent.mkdir(parents=True, exist_ok=True)

        cached_rep: EvaluationRunReport | None = None
        if skip_existing and rep_path.exists():
            try:
                cand_rep = _load_strict_model_json(rep_path, EvaluationRunReport)
                if _is_complete_run_report(
                    cand_rep,
                    tier=tier,
                    mode=mode,
                    expected_n=expected_n,
                    target_ids=target_ids,
                    seed=seed,
                    beta=beta,
                    verify_invariance=verify_invariance,
                    expected_tier=tier,
                    expected_eval_mode=mode,
                    expected_target_ids=target_ids if is_subset else manifest_target_ids,
                    expected_manifest_sha256=manifest_sha,
                    expected_harness_version=HARNESS_VERSION,
                    expected_solver_name=solver_name,
                ):
                    cached_rep = cand_rep
            except (OSError, json.JSONDecodeError, ValueError):
                cached_rep = None

        if cached_rep is not None:
            rep = cached_rep
            ov = rep.aggregate_summary.get("overall", {})
            inv = rep.invariance_check or {}
            summaries.append(
                {
                    "solver_name": solver_name,
                    "tier": tier,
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
                f"[SKIP:{tier}] {solver_name:28s} PR-AUC={_fmt_metric(ov.get('mean_pr_auc'))} failed={rep.n_failed}",
                flush=True,
            )
            continue

        t0 = time.perf_counter()
        solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
        rep = evaluate_solver(
            solver_obj,
            tier=tier,
            mode=mode,
            beta=beta,
            seed=seed,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            target_ids=target_ids,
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
                "tier": tier,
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
            f"[DONE:{tier}] {solver_name:28s} PR-AUC={_fmt_metric(ov.get('mean_pr_auc'))} "
            f"AUROC={_fmt_metric(ov.get('mean_auroc'))} "
            f"inv={inv.get('passed')}({max_drift}) failed={rep.n_failed} ({wall:.1f}s)",
            flush=True,
        )
        del solver_obj
        gc.collect()
    return summaries


def run_kinase_evaluations(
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
    """Run ``evalpipe`` evaluation on auxiliary cohort ``aux_kinase_allostery`` (n=18)."""
    return run_full_evaluations(
        solver_names,
        output_dir=output_dir,
        tier=AUX_KINASE_TIER,
        target_ids=target_ids,
        mode=mode,
        seed=seed,
        beta=beta,
        timeout_sec=timeout_sec,
        stall_timeout_sec=stall_timeout_sec,
        verify_invariance=verify_invariance,
        skip_existing=skip_existing,
    )


_SPECIFICITY_ROW_EXCLUDED_FIELDS: set[str] = {
    "harness_version",
    "timestamp_utc",
    "git_commit_sha",
    "git_dirty",
    "positive_tier",
    "negative_tier",
    "positive_manifest_sha256",
    "negative_manifest_sha256",
    "beta",
    "seed",
    "timeout_sec",
    "stall_timeout_sec",
    "n_spatial_permutations",
    "solver_spec",
    "solver_sha256",
    "solver_metadata",
    "positive_records",
    "negative_records",
}


_PSEUDO_SEED_EXCLUDED_KEYS: frozenset[str] = frozenset({"negative_records", "positive_records"})


def _compact_pseudo_seed_diagnostic(psd: Any) -> Any:
    """Strip bulky per-target record lists from ``pseudo_seed_diagnostic``, keeping scalar diagnostics."""
    if not isinstance(psd, dict):
        return psd
    return {k: v for k, v in psd.items() if k not in _PSEUDO_SEED_EXCLUDED_KEYS}


def _merge_paradigm_rows(
    out_path: Path,
    new_rows: list[dict[str, Any]],
    pdir: str,
    *,
    is_subset: bool,
    eval_mode: str | None = None,
    seed: int | None = None,
    beta: float | None = None,
    manifest_sha256: str | None = None,
    harness_version: str | None = HARNESS_VERSION,
    positive_manifest_sha256: str | None = None,
    n_spatial_permutations: int | None = None,
    normalize_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Merge updated solver rows into an existing paradigm aggregate JSON on disk.

    Preserves non-subset solvers in canonical registry order during incremental
    ``--solvers <subset>`` full-cohort refreshes (strictly within compatible
    ``(eval_mode, seed, beta, manifest_sha256, harness_version[, positive_manifest_sha256, n_spatial_permutations])``
    provenance), and prevents partial-target (``--targets`` / ``--neg-targets``) smoke runs from
    clobbering an existing full-cohort aggregate summary on disk.
    """
    existing_data: dict[str, Any] | None = None
    if out_path.exists():
        try:
            loaded = _loads_strict_json(out_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_data = loaded
        except (OSError, json.JSONDecodeError, ValueError):
            existing_data = None

    if is_subset:
        if existing_data is not None and not existing_data.get("target_subset_applied"):
            return list(new_rows), False
        return list(new_rows), True

    by_name: dict[str, dict[str, Any]] = {}
    if (
        existing_data is not None
        and not existing_data.get("target_subset_applied")
        and _bundle_provenance_matches(
            existing_data,
            eval_mode=eval_mode,
            seed=seed,
            beta=beta,
            manifest_sha256=manifest_sha256,
            harness_version=harness_version,
            positive_manifest_sha256=positive_manifest_sha256,
            n_spatial_permutations=n_spatial_permutations,
        )
    ):
        raw_existing = existing_data.get("solvers", [])
        if isinstance(raw_existing, list):
            for row in raw_existing:
                if isinstance(row, dict) and row.get("solver_name"):
                    cleaned = normalize_fn(row) if normalize_fn is not None else dict(row)
                    by_name[str(cleaned["solver_name"])] = cleaned

    for row in new_rows:
        if isinstance(row, dict) and row.get("solver_name"):
            cleaned = normalize_fn(row) if normalize_fn is not None else dict(row)
            by_name[str(cleaned["solver_name"])] = cleaned

    canonical_order = list(solvers_for_paradigm(pdir, include_sanity=(pdir == "classical"), include_ablations=True))
    canonical_set = set(canonical_order)
    ordered_rows = [by_name[s] for s in canonical_order if s in by_name]
    ordered_rows.extend(by_name[s] for s in by_name if s not in canonical_set)
    return ordered_rows, True


def _specificity_report_runtime_sec(rep: SpecificityReport) -> float:
    """Sum finite non-negative per-target ``runtime_sec`` across positive, negative, and pseudo-seed records."""
    total = 0.0
    for rec in (*rep.positive_records, *rep.negative_records):
        rt = _finite_float(rec.runtime_sec)
        if rt is not None and rt > 0.0:
            total += rt
    psd = rep.pseudo_seed_diagnostic
    if isinstance(psd, dict):
        psd_recs = psd.get("negative_records")
        if isinstance(psd_recs, list):
            for item in psd_recs:
                raw_rt = item.get("runtime_sec") if isinstance(item, dict) else getattr(item, "runtime_sec", None)
                rt = _finite_float(raw_rt)
                if rt is not None and rt > 0.0:
                    total += rt
    return total


def _specificity_report_to_summary_row(
    solver_name: str,
    rep: SpecificityReport,
    *,
    wall_sec: float,
) -> dict[str, Any]:
    """Serialize all ``SpecificityReport`` scalar/diagnostic fields losslessly for summary JSONs."""
    dumped = rep.model_dump(mode="json", exclude=_SPECIFICITY_ROW_EXCLUDED_FIELDS)
    if "pseudo_seed_diagnostic" in dumped:
        dumped["pseudo_seed_diagnostic"] = _compact_pseudo_seed_diagnostic(dumped["pseudo_seed_diagnostic"])
    return {
        "solver_name": solver_name,
        "taxonomy_group": rep.solver_metadata.taxonomy_group,
        "hybrid_subtype": rep.solver_metadata.hybrid_subtype,
        "track": rep.solver_metadata.track,
        "uses_orthosteric_seed": rep.solver_metadata.uses_orthosteric_seed,
        **dumped,
        "wall_sec": round(wall_sec, 2),
    }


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
    """Run native ``evalpipe`` specificity calibration and write uniform Protocol v3.5 summaries."""
    with _scoped_external_solvers(_external_tokens_from_solver_list(solver_names)):
        return _run_specificity_stage_scoped(
            solver_names,
            output_dir=output_dir,
            target_ids=target_ids,
            neg_target_ids=neg_target_ids,
            seed=seed,
            beta=beta,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            n_spatial_permutations=n_spatial_permutations,
            skip_existing=skip_existing,
        )


def _run_specificity_stage_scoped(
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
    """Inner specificity calibration loop executed under scoped external solver bindings."""
    pos_manifest, pos_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    rn_manifest, rn_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, RIGID_NEG_TIER)
    full_pos_ids = [
        e.target_id
        for e in pos_manifest.entries
        if e.stratum not in ("blind", "rigid_negative") and len(e.allosteric_residues) > 0
    ]
    full_neg_ids = [e.target_id for e in rn_manifest.entries]
    expected_n_pos = len(full_pos_ids)
    expected_n_neg = len(full_neg_ids)
    is_subset = target_ids is not None or neg_target_ids is not None
    by_paradigm: dict[str, list[dict[str, Any]]] = {}

    for raw_solver in solver_names:
        solver_name = _normalize_solver_token(raw_solver)
        pdir = solver_paradigm_dir(solver_name)
        sp_path = (
            subset_specificity_report_path(output_dir, solver_name)
            if is_subset
            else specificity_report_path(output_dir, solver_name)
        )
        sp_path.parent.mkdir(parents=True, exist_ok=True)
        spec = solver_spec_string(solver_name)

        t0 = time.perf_counter()
        cached_rep: SpecificityReport | None = None
        if skip_existing and sp_path.exists():
            try:
                cand_rep = _load_strict_model_json(sp_path, SpecificityReport)
                if _is_complete_specificity_report(
                    cand_rep,
                    expected_n_pos=expected_n_pos,
                    expected_n_neg=expected_n_neg,
                    pos_target_ids=target_ids,
                    neg_target_ids=neg_target_ids,
                    expected_pos_target_ids=target_ids if target_ids is not None else full_pos_ids,
                    expected_neg_target_ids=neg_target_ids if neg_target_ids is not None else full_neg_ids,
                    seed=seed,
                    beta=beta,
                    n_spatial_permutations=n_spatial_permutations,
                    expected_positive_tier=LOCKED_TIER,
                    expected_negative_tier=RIGID_NEG_TIER,
                    expected_solver_name=solver_name,
                    expected_positive_manifest_sha256=pos_sha,
                    expected_negative_manifest_sha256=rn_sha,
                    expected_harness_version=HARNESS_VERSION,
                ):
                    cached_rep = cand_rep
            except (OSError, json.JSONDecodeError, ValueError):
                cached_rep = None

        if cached_rep is not None:
            rep = cached_rep
            wall_sec = _specificity_report_runtime_sec(rep)
        else:
            solver_obj, solver_sha = load_solver(spec, base_dir=REPO_ROOT)
            rep = evaluate_specificity(
                solver_obj,
                positive_tier=LOCKED_TIER,
                negative_tier=RIGID_NEG_TIER,
                target_ids=target_ids,
                negative_target_ids=neg_target_ids,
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

        row = _specificity_report_to_summary_row(solver_name, rep, wall_sec=wall_sec)
        by_paradigm.setdefault(pdir, []).append(row)
        print(
            f"[SPEC] {solver_name:28s} status={rep.status:28s} "
            f"Z_spatial={_fmt_metric(rep.z_spatial_sep_auroc)} "
            f"H*_ann={_fmt_metric(rep.h_star_annular_sep_auroc)} "
            f"FAR={_fmt_metric(rep.adaptive_far)} ({wall_sec:.1f}s)",
            flush=True,
        )

    written: dict[str, dict[str, Any]] = {}
    for pdir, rows in by_paradigm.items():
        out_path = specificity_summary_path(output_dir, pdir)
        merged_rows, should_write = _merge_paradigm_rows(
            out_path,
            rows,
            pdir,
            is_subset=is_subset,
            eval_mode="full",
            seed=seed,
            beta=beta,
            manifest_sha256=rn_sha,
            harness_version=HARNESS_VERSION,
            positive_manifest_sha256=pos_sha,
            n_spatial_permutations=n_spatial_permutations,
            normalize_fn=_normalize_specificity_row,
        )
        payload: dict[str, Any] = {
            **_base_stamp(manifest_sha256=rn_sha, tier=RIGID_NEG_TIER, eval_mode="full", seed=seed, beta=beta),
            "positive_tier": LOCKED_TIER,
            "negative_tier": RIGID_NEG_TIER,
            "positive_manifest_sha256": pos_sha,
            "paradigm": pdir,
            "n_spatial_permutations": int(n_spatial_permutations),
            "solvers": merged_rows,
        }
        if is_subset:
            payload["target_subset_applied"] = True
        if should_write:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        written[pdir] = payload
    return written


def _run_resolution_degradation_ablation(
    solver_names: list[str],
    *,
    degradation: Literal["r2", "r3"],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run synthetic ``R1 -> R2`` or ``R1 -> R3`` ablation with seed stripping and watchdog enforcement."""
    with _scoped_external_solvers(_external_tokens_from_solver_list(solver_names)):
        return _run_resolution_degradation_ablation_scoped(
            solver_names,
            degradation=degradation,
            output_dir=output_dir,
            target_ids=target_ids,
            mode=mode,
            seed=seed,
            beta=beta,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            verify_invariance=verify_invariance,
        )


def _run_resolution_degradation_ablation_scoped(
    solver_names: list[str],
    *,
    degradation: Literal["r2", "r3"],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = False,
) -> dict[str, dict[str, Any]]:
    """Inner resolution-degradation ablation loop executed under scoped external solver bindings."""
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    full_target_ids = [e.target_id for e in manifest.entries]
    entries = list(manifest.entries)
    if target_ids is not None:
        emap = {e.target_id: e for e in entries}
        missing = [t for t in target_ids if t not in emap]
        if missing:
            raise ValueError(f"Unknown target_id(s) for R1->{degradation.upper()} ablation: {missing}")
        entries = [emap[t] for t in target_ids]

    degrade_fn = degrade_structure_to_r2 if degradation == "r2" else degrade_structure_to_r3
    degraded: list[tuple[Any, Any, Any]] = []
    for entry in entries:
        min_seq, max_seq = entry_seq_bounds(entry)
        struct_r1 = load_and_clean_structure(
            REPO_ROOT / entry.apo_cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        struct_deg = degrade_fn(struct_r1)
        graph_deg = build_structural_graph(struct_deg, beta=beta)
        degraded.append((entry, struct_deg, graph_deg))

    prefix = degradation  # "r2" or "r3"
    tag = f"R1->{degradation.upper()}"
    is_subset = target_ids is not None
    normalized_solvers = [_normalize_solver_token(s) for s in solver_names]
    requested_pdirs = list(dict.fromkeys(solver_paradigm_dir(s) for s in normalized_solvers))
    pdir_solvers: dict[str, set[str]] = {}
    for s in normalized_solvers:
        pdir_solvers.setdefault(solver_paradigm_dir(s), set()).add(s)
    exp_inv_passed: bool | None = True if verify_invariance else None
    use_subsets_only = bool(
        is_subset
        and target_ids is not None
        and any(
            _has_matching_subset_reports(
                output_dir,
                pdir,
                mode=mode,
                tier=LOCKED_TIER,
                target_ids=target_ids,
                seed=seed,
                beta=beta,
                manifest_sha256=manifest_sha,
                harness_version=HARNESS_VERSION,
                expected_invariance_passed=exp_inv_passed,
                allowed_solvers=pdir_solvers[pdir],
            )
            for pdir in requested_pdirs
        )
    )
    by_paradigm: dict[str, list[dict[str, Any]]] = {}

    for solver_name in normalized_solvers:
        pdir = solver_paradigm_dir(solver_name)
        spec = solver_spec_string(solver_name)
        solver_obj, _ = load_solver(spec, base_dir=REPO_ROOT)
        meta = SolverMetadata.model_validate(solver_obj.metadata)

        r1_ov: dict[str, Any] = {}
        r1_n_failed: int | None = None
        _, r1_rep = _resolve_verified_run_report(
            output_dir,
            solver_name,
            mode,
            tier=LOCKED_TIER,
            target_ids=target_ids,
            subsets_only=use_subsets_only,
            full_only=(is_subset and not use_subsets_only),
            seed=seed,
            beta=beta,
            manifest_sha256=manifest_sha,
            harness_version=HARNESS_VERSION,
            expected_target_ids=full_target_ids,
            expected_invariance_passed=exp_inv_passed,
            warn_tag=tag,
            warn_label="R1 baseline",
        )
        if r1_rep is not None:
            if target_ids is not None:
                wanted_tids = {e.target_id for e in entries}
                r1_sub_recs = [r for r in r1_rep.records if r.target_id in wanted_tids]
                if r1_sub_recs:
                    r1_sub_agg = _summarize_subset_records(r1_sub_recs)
                    r1_ov = r1_sub_agg.get("overall", {})
                    r1_n_failed = int(r1_sub_agg.get("n_failed", 0))
            else:
                r1_ov = r1_rep.aggregate_summary.get("overall", {})
                r1_n_failed = r1_rep.n_failed

        t0 = time.perf_counter()
        deg_records = []
        error_samples: list[str] = []
        for entry, struct_deg, graph_deg in degraded:
            # Strictly enforce runtime seed stripping AND watchdog execution.
            effective_ortho = list(entry.orthosteric_residues) if meta.uses_orthosteric_seed else []
            solver_out, err_msg, fail_status, elapsed_sec = _invoke_solver_safely(
                solver_obj,
                struct_deg,
                graph_deg,
                effective_ortho,
                seed=seed,
                timeout_sec=timeout_sec,
                stall_timeout_sec=stall_timeout_sec,
            )
            if err_msg is not None and len(error_samples) < 2:
                error_samples.append(f"{entry.target_id}: {err_msg}")

            rec = _score_degraded_target(
                entry,
                struct_deg,
                solver_out,
                error_message=err_msg,
                failure_status=fail_status or "failed_crash",
                elapsed_runtime_sec=elapsed_sec,
            )
            deg_records.append(rec)

        deg_agg = _summarize_subset_records(deg_records)
        deg_ov = deg_agg["overall"]
        n_total = len(deg_records)
        n_failed = int(deg_agg["n_failed"])
        n_ok = n_total - n_failed
        wall_sec = time.perf_counter() - t0

        r1_pr = r1_ov.get("mean_pr_auc")
        deg_pr = deg_ov.get("mean_pr_auc")
        r1_au = r1_ov.get("mean_auroc")
        deg_au = deg_ov.get("mean_auroc")
        r1_ji = r1_ov.get("mean_max_ji_top5")
        deg_ji = deg_ov.get("mean_max_ji_top5")

        if n_failed == n_total:
            compat = "incompatible"
        elif n_failed > 0:
            compat = "partial"
        elif degradation == "r3" and meta.r3_policy == "sequence_only":
            compat = "sequence_only"
        elif degradation == "r3" and meta.r3_policy == "reconstructed_geometry":
            compat = "reconstructed"
        else:
            compat = "native"

        row: dict[str, Any] = {
            "solver_name": solver_name,
            "taxonomy_group": meta.taxonomy_group,
            "hybrid_subtype": meta.hybrid_subtype,
            "track": meta.track,
            "family": meta.family,
            "r3_policy": meta.r3_policy,
            f"{prefix}_compatibility": compat,
            "n_targets_total": n_total,
            "r1_n_failed": r1_n_failed,
            f"{prefix}_n_ok": n_ok,
            f"{prefix}_n_failed": n_failed,
            f"{prefix}_failure_rate": round(n_failed / n_total, 4) if n_total else 0.0,
            "r1_mean_pr_auc": round(float(r1_pr), 6) if r1_pr is not None else None,
            f"{prefix}_mean_pr_auc": round(float(deg_pr), 6) if deg_pr is not None else None,
            "delta_pr_auc": (round(float(deg_pr - r1_pr), 6) if (r1_pr is not None and deg_pr is not None) else None),
            "r1_mean_auroc": round(float(r1_au), 6) if r1_au is not None else None,
            f"{prefix}_mean_auroc": round(float(deg_au), 6) if deg_au is not None else None,
            "delta_auroc": (round(float(deg_au - r1_au), 6) if (r1_au is not None and deg_au is not None) else None),
            "r1_mean_max_ji_top5": round(float(r1_ji), 6) if r1_ji is not None else None,
            f"{prefix}_mean_max_ji_top5": round(float(deg_ji), 6) if deg_ji is not None else None,
            "delta_max_ji_top5": (
                round(float(deg_ji - r1_ji), 6) if (r1_ji is not None and deg_ji is not None) else None
            ),
            f"{prefix}_preformed_pr_auc": (
                round(float(deg_agg["preformed"]["mean_pr_auc"]), 6)
                if deg_agg["preformed"].get("mean_pr_auc") is not None
                else None
            ),
            f"{prefix}_cryptic_pr_auc": (
                round(float(deg_agg["cryptic"]["mean_pr_auc"]), 6)
                if deg_agg["cryptic"].get("mean_pr_auc") is not None
                else None
            ),
            "wall_sec": round(wall_sec, 2),
            "error_samples": error_samples,
        }
        by_paradigm.setdefault(pdir, []).append(row)
        print(
            f"[{tag}] {solver_name:28s} compat={compat:13s} ok={n_ok:2d}/{n_total} "
            f"PR-AUC: {_fmt_metric(r1_pr)} -> {_fmt_metric(deg_pr)} ({wall_sec:.1f}s)",
            flush=True,
        )
        del solver_obj, deg_records
        gc.collect()

    written: dict[str, dict[str, Any]] = {}
    kind = f"r1_to_{prefix}"
    for pdir, rows in by_paradigm.items():
        out_path = ablation_report_path(output_dir, pdir, kind)
        merged_rows, should_write = _merge_paradigm_rows(
            out_path,
            rows,
            pdir,
            is_subset=is_subset,
            eval_mode=mode,
            seed=seed,
            beta=beta,
            manifest_sha256=manifest_sha,
            harness_version=HARNESS_VERSION,
        )
        payload: dict[str, Any] = {
            **_base_stamp(manifest_sha256=manifest_sha, tier=LOCKED_TIER, eval_mode=mode, seed=seed, beta=beta),
            "paradigm": pdir,
            "ablation": f"synthetic_{kind}",
            "n_targets": len(degraded),
            "solvers": merged_rows,
        }
        if is_subset:
            payload["target_subset_applied"] = True
        if should_write:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        written[pdir] = payload
    return written


def run_r1_to_r2_ablations(
    solver_names: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run synthetic ``R1 -> R2`` backbone+C-beta degradation ablation uniformly across paradigms."""
    return _run_resolution_degradation_ablation(
        solver_names,
        degradation="r2",
        output_dir=output_dir,
        target_ids=target_ids,
        mode=mode,
        seed=seed,
        beta=beta,
        timeout_sec=timeout_sec,
        stall_timeout_sec=stall_timeout_sec,
        verify_invariance=verify_invariance,
    )


def run_r1_to_r3_ablations(
    solver_names: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_ids: list[str] | None = None,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stall_timeout_sec: float = DEFAULT_STALL_TIMEOUT_SEC,
    verify_invariance: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run synthetic ``R1 -> R3`` C-alpha degradation ablation uniformly across paradigms."""
    return _run_resolution_degradation_ablation(
        solver_names,
        degradation="r3",
        output_dir=output_dir,
        target_ids=target_ids,
        mode=mode,
        seed=seed,
        beta=beta,
        timeout_sec=timeout_sec,
        stall_timeout_sec=stall_timeout_sec,
        verify_invariance=verify_invariance,
    )


def _stepdown_holm_padded(raw_p_values: list[float], family_size: int) -> list[float]:
    if not raw_p_values:
        return []
    m_eff = max(len(raw_p_values), int(family_size))
    padded = list(raw_p_values) + [1.0] * (m_eff - len(raw_p_values))
    adj = holm_bonferroni(padded)
    return [float(adj[i]) for i in range(len(raw_p_values))]


def _recompute_nsg_after_holm(nsg: dict[str, Any], p_pr: float, p_au: float) -> bool:
    """Update Holm p-values on a neutral_superiority_gate dict and recompute all pass booleans."""
    pr_g = nsg.get("pr_auc_gate") or {}
    au_g = nsg.get("auroc_gate") or {}
    prev = nsg.get("prevalence_neutrality") or {}

    alpha = float((pr_g.get("thresholds") or {}).get("alpha", 0.05))
    pr_g["p_holm"] = p_pr
    pr_crit = dict(pr_g.get("criteria") or {})
    pr_crit["pass_p_holm"] = bool(p_pr < alpha)
    pr_g["criteria"] = pr_crit
    enforce_stratum = bool((pr_g.get("thresholds") or {}).get("enforce_stratum_guard", True))
    core_pr_ok = bool(
        pr_crit.get("pass_p_holm")
        and pr_crit.get("pass_practical_delta")
        and pr_crit.get("pass_r_rb")
        and pr_crit.get("pass_bca_lcl")
    )
    if enforce_stratum:
        pr_passed = bool(
            core_pr_ok
            and pr_crit.get("pass_no_stratum_cancellation", True)
            and pr_crit.get("pass_ipw_positive", True)
            and pr_crit.get("pass_stratum_non_regression", True)
        )
    else:
        pr_passed = core_pr_ok
    pr_g["passed"] = pr_passed
    au_g["p_holm"] = p_au

    nsg_passed = bool(pr_passed and bool(au_g.get("passed")) and bool(prev.get("prevalence_neutral_pass")))
    nsg["passed"] = nsg_passed
    nsg["criteria"] = {
        "pass_pr_auc_gate": pr_passed,
        "pass_auroc_co_gate": bool(au_g.get("passed")),
        "pass_prevalence_neutrality": bool(prev.get("prevalence_neutral_pass")),
    }
    nsg["pr_auc_gate"] = pr_g
    nsg["auroc_gate"] = au_g
    return nsg_passed


def _apply_stepdown_holm_to_pair_dicts(
    comp_dicts: list[dict[str, Any]],
    *,
    global_m: int,
    family_size: int | None = None,
) -> list[dict[str, Any]]:
    """Apply true step-down Holm-Bonferroni across heterogeneous paired comparisons.

    Prevents single-candidate ``compare_runs([cand])`` calls from degrading step-down Holm
    into conservative Bonferroni when each pair has a distinct baseline or target subset.
    """
    comp_indices: list[int] = []
    raw_pr: list[float] = []
    raw_au: list[float] = []
    cc_raw_pr: list[float] = []
    cc_raw_au: list[float] = []

    for idx, c in enumerate(comp_dicts):
        if not bool(c.get("parity_comparable")):
            continue
        nsg = c.get("neutral_superiority_gate") or {}
        pr_w = ((nsg.get("pr_auc_gate") or {}).get("wilcoxon") or {}).get("p_one_sided_greater")
        au_w = ((nsg.get("auroc_gate") or {}).get("wilcoxon") or {}).get("p_one_sided_greater")
        cc_sum = c.get("cluster_collapsed_summary") or {}
        cc_nsg = cc_sum.get("neutral_superiority_gate") or {}
        cc_pr_w = ((cc_nsg.get("pr_auc_gate") or {}).get("wilcoxon") or {}).get("p_one_sided_greater")
        cc_au_w = ((cc_nsg.get("auroc_gate") or {}).get("wilcoxon") or {}).get("p_one_sided_greater")

        comp_indices.append(idx)
        raw_pr.append(float(pr_w) if pr_w is not None else 1.0)
        raw_au.append(float(au_w) if au_w is not None else 1.0)
        cc_raw_pr.append(float(cc_pr_w) if cc_pr_w is not None else 1.0)
        cc_raw_au.append(float(cc_au_w) if cc_au_w is not None else 1.0)

    m_fam = max(len(comp_indices), int(family_size)) if family_size is not None else max(1, len(comp_indices))
    m_glob = max(m_fam, int(global_m))

    adj_pr = _stepdown_holm_padded(raw_pr, m_fam)
    adj_au = _stepdown_holm_padded(raw_au, m_fam)
    g_adj_pr = _stepdown_holm_padded(raw_pr, m_glob)
    g_adj_au = _stepdown_holm_padded(raw_au, m_glob)
    cc_adj_pr = _stepdown_holm_padded(cc_raw_pr, m_fam)
    cc_adj_au = _stepdown_holm_padded(cc_raw_au, m_fam)
    g_cc_adj_pr = _stepdown_holm_padded(cc_raw_pr, m_glob)
    g_cc_adj_au = _stepdown_holm_padded(cc_raw_au, m_glob)

    pos_map = {idx: pos for pos, idx in enumerate(comp_indices)}
    updated: list[dict[str, Any]] = []

    for idx, orig in enumerate(comp_dicts):
        c = json.loads(json.dumps(orig, allow_nan=False))
        n_paired = int(c.get("n_paired_targets") or 0)
        p_min_exact = 2.0 ** (-n_paired) if n_paired > 0 else 1.0
        c["n_family_tests"] = m_fam
        c["global_holm_family_size"] = m_glob
        c["holm_mathematically_infeasible"] = bool(n_paired <= 0 or (float(m_fam) * p_min_exact >= 0.05))
        c["global_holm_mathematically_infeasible"] = bool(n_paired <= 0 or (float(m_glob) * p_min_exact >= 0.05))

        if idx in pos_map:
            pos = pos_map[idx]
            p_pr = adj_pr[pos]
            p_au = adj_au[pos]
            c["global_p_holm_pr_auc"] = g_adj_pr[pos]
            c["global_p_holm_auroc"] = g_adj_au[pos]
            c["global_cc_p_holm_pr_auc"] = g_cc_adj_pr[pos]
            c["global_cc_p_holm_auroc"] = g_cc_adj_au[pos]

            nsg = c.get("neutral_superiority_gate") or {}
            nsg_passed = _recompute_nsg_after_holm(nsg, p_pr, p_au)
            c["neutral_superiority_gate"] = nsg
            c["verdict"] = "SUPERIOR" if nsg_passed else "NOT_SUPERIOR"

            cc_sum = c.get("cluster_collapsed_summary")
            if isinstance(cc_sum, dict) and isinstance(cc_sum.get("neutral_superiority_gate"), dict):
                cc_nsg = cc_sum["neutral_superiority_gate"]
                _recompute_nsg_after_holm(cc_nsg, cc_adj_pr[pos], cc_adj_au[pos])
                cc_sum["neutral_superiority_gate"] = cc_nsg

        # Validate schema integrity via PairwiseComparisonResult
        updated.append(PairwiseComparisonResult.model_validate(c).model_dump(mode="json"))
    return updated


def _compact_comparison_entry(
    c: PairwiseComparisonResult | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Distill a ``PairwiseComparisonResult`` via ``evalpipe.contract.distill_comparison_entry``."""
    if c is None:
        return None
    comp = c if isinstance(c, PairwiseComparisonResult) else PairwiseComparisonResult.model_validate(c)
    distilled: DistilledComparisonEntry = distill_comparison_entry(comp)
    return distilled.model_dump(mode="json")


def _compact_compare_report(rep: ComparisonReport | dict[str, Any]) -> dict[str, Any]:
    """Distill a ``ComparisonReport`` via ``evalpipe.contract.distill_comparison_report``."""
    report = rep if isinstance(rep, ComparisonReport) else ComparisonReport.model_validate(rep)
    distilled: DistilledComparisonReport = distill_comparison_report(report)
    return distilled.model_dump(mode="json")


def _write_compact_json(path: Path, payload: dict[str, Any]) -> int:
    """Write JSON strictly under the ``256,000`` byte repository hygiene cap."""
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    size = len(text.encode("utf-8"))
    if size > MAX_EXPERIMENT_JSON_BYTES:
        text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
        size = len(text.encode("utf-8"))
    if size > MAX_EXPERIMENT_JSON_BYTES:
        raise ValueError(f"{path} exceeds {MAX_EXPERIMENT_JSON_BYTES:,} byte cap ({size:,} bytes)")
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
    include_ablations: bool = False,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    verify_invariance: bool | None = None,
    extra_solvers: list[str] | None = None,
) -> dict[str, Any]:
    """Run ``evalpipe compare`` families across all 5 paradigms under ``<output_dir>/unified/``."""
    with _scoped_external_solvers(extra_solvers):
        return _run_comparisons_stage_scoped(
            paradigms,
            output_dir=output_dir,
            results_dir=results_dir,
            classical_leader=classical_leader,
            target_ids=target_ids,
            include_ablations=include_ablations,
            mode=mode,
            seed=seed,
            beta=beta,
            verify_invariance=verify_invariance,
            extra_solvers=extra_solvers,
        )


def _run_comparisons_stage_scoped(
    paradigms: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    classical_leader: str | None = None,
    target_ids: list[str] | None = None,
    include_ablations: bool = False,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    verify_invariance: bool | None = None,
    extra_solvers: list[str] | None = None,
) -> dict[str, Any]:
    """Inner comparison stage executed under scoped external solver bindings."""
    classical_leader = validate_classical_leader(classical_leader)
    t1_manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    full_tier1_ids = [e.target_id for e in t1_manifest.entries]
    is_subset = target_ids is not None
    expected_full_tids: list[str] = full_tier1_ids
    cmp_out_dir = comparison_output_dir(output_dir, mode=mode, is_subset=is_subset)
    cmp_out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = comparisons_bundle_path(output_dir, mode=mode, is_subset=is_subset)

    requested_pdirs = [paradigm_dir_name(p) for p in paradigms]
    extra_by_pdir: dict[str, list[str]] = {}
    for raw_ext in extra_solvers or ():
        ext_name = _normalize_solver_token(raw_ext)
        ext_pdir = solver_paradigm_dir(ext_name)
        extra_by_pdir.setdefault(ext_pdir, [])
        if ext_name not in extra_by_pdir[ext_pdir]:
            extra_by_pdir[ext_pdir].append(ext_name)

    explicit_inv_parity: bool | None = bool(verify_invariance) if verify_invariance is not None else None
    use_subsets_only = bool(
        is_subset
        and target_ids is not None
        and any(
            _has_matching_subset_reports(
                output_dir,
                pdir,
                mode=mode,
                tier=LOCKED_TIER,
                target_ids=target_ids,
                seed=seed,
                beta=beta,
                manifest_sha256=manifest_sha,
                harness_version=HARNESS_VERSION,
                expected_invariance_passed=explicit_inv_parity,
                include_sanity=False,
                include_ablations=include_ablations,
                extra_solvers=extra_by_pdir.get(pdir),
            )
            for pdir in requested_pdirs
        )
    )
    full_only_flag = is_subset and not use_subsets_only

    # Pin active invariance parity when explicitly specified (e.g. --no-verify-invariance pins
    # active_inv_parity=False); otherwise infer from provenance- & cohort-verified non-sanity solvers
    # (preferring inv=True over inv=None).
    active_inv_parity: bool | None
    if explicit_inv_parity is not None:
        active_inv_parity = explicit_inv_parity
    else:
        observed_parities: set[bool] = set()
        for pdir in requested_pdirs:
            probe_solvers = list(solvers_for_paradigm(pdir, include_sanity=False, include_ablations=False))
            for ext_name in extra_by_pdir.get(pdir, ()):
                if ext_name not in probe_solvers:
                    probe_solvers.append(ext_name)
            for sname in probe_solvers:
                _, probe_rep = _resolve_verified_run_report(
                    output_dir,
                    sname,
                    mode,
                    tier=LOCKED_TIER,
                    target_ids=target_ids,
                    subsets_only=use_subsets_only,
                    full_only=full_only_flag,
                    seed=seed,
                    beta=beta,
                    manifest_sha256=manifest_sha,
                    harness_version=HARNESS_VERSION,
                    expected_target_ids=expected_full_tids,
                )
                if probe_rep is not None:
                    inv_p = _report_invariance_parity(probe_rep)
                    if inv_p is not None:
                        observed_parities.add(inv_p)
        if not observed_parities:
            fallback_probe_names: list[str] = [n for n in (classical_leader, "fpocket_volume", "p2rank") if n]
            if "classical" in requested_pdirs:
                fallback_probe_names.extend(list_solvers("sanity_control"))
            for sname in dict.fromkeys(fallback_probe_names):
                _, probe_rep = _resolve_verified_run_report(
                    output_dir,
                    sname,
                    mode,
                    tier=LOCKED_TIER,
                    target_ids=target_ids,
                    subsets_only=use_subsets_only,
                    full_only=full_only_flag,
                    seed=seed,
                    beta=beta,
                    manifest_sha256=manifest_sha,
                    harness_version=HARNESS_VERSION,
                    expected_target_ids=expected_full_tids,
                )
                if probe_rep is not None:
                    inv_p = _report_invariance_parity(probe_rep)
                    if inv_p is not None:
                        observed_parities.add(inv_p)
        if not observed_parities:
            for pdir in CORE_PARADIGMS:
                if pdir in requested_pdirs:
                    continue
                for sname in solvers_for_paradigm(pdir, include_sanity=False, include_ablations=False):
                    _, probe_rep = _resolve_verified_run_report(
                        output_dir,
                        sname,
                        mode,
                        tier=LOCKED_TIER,
                        target_ids=target_ids,
                        subsets_only=use_subsets_only,
                        full_only=full_only_flag,
                        seed=seed,
                        beta=beta,
                        manifest_sha256=manifest_sha,
                        harness_version=HARNESS_VERSION,
                        expected_target_ids=expected_full_tids,
                    )
                    if probe_rep is not None:
                        inv_p = _report_invariance_parity(probe_rep)
                        if inv_p is not None:
                            observed_parities.add(inv_p)
        active_inv_parity = True if True in observed_parities else (False if False in observed_parities else None)

    existing_paradigms: dict[str, Any] = {}
    if not is_subset and bundle_path.exists():
        existing_bundle = _load_verified_aggregate(
            bundle_path,
            expected_eval_mode=mode,
            expected_seed=seed,
            expected_beta=beta,
            expected_manifest_sha256=manifest_sha,
            expected_harness_version=HARNESS_VERSION,
            expected_invariance_verified=active_inv_parity,
            expected_n_targets=len(full_tier1_ids),
        )
        if existing_bundle is not None and isinstance(existing_bundle.get("paradigms"), dict):
            existing_top_leader = existing_bundle.get("classical_leader")
            for pkey, pval in existing_bundle["paradigms"].items():
                if isinstance(pval, dict):
                    p_copy = dict(pval)
                    if "classical_leader" not in p_copy:
                        p_copy["classical_leader"] = _infer_paradigm_classical_leader(
                            p_copy,
                            fallback_leader=existing_top_leader,
                        )
                    existing_paradigms[pkey] = p_copy

    resolved_cache: dict[str, Path | None] = {}
    verified_reports: dict[Path, EvaluationRunReport] = {}

    def _resolve(sname: str) -> Path | None:
        if sname in resolved_cache:
            return resolved_cache[sname]
        rp, rep = _resolve_verified_run_report(
            output_dir,
            sname,
            mode,
            tier=LOCKED_TIER,
            target_ids=target_ids,
            subsets_only=use_subsets_only,
            full_only=full_only_flag,
            seed=seed,
            beta=beta,
            manifest_sha256=manifest_sha,
            harness_version=HARNESS_VERSION,
            expected_target_ids=expected_full_tids,
            expected_invariance_passed=active_inv_parity,
            warn_tag="compare",
        )
        if rp is not None and rep is not None:
            if _report_invariance_parity(rep) is None:
                print(
                    f"[WARN:compare] Skipping report with failed invariance_check for {sname} ({rp}).",
                    file=sys.stderr,
                )
                resolved_cache[sname] = None
                return None
            verified_reports[rp] = rep
            resolved_cache[sname] = rp
            return rp
        resolved_cache[sname] = None
        return None

    def _non_blind_target_set(rp: Path) -> set[str]:
        rep = verified_reports[rp]
        return {r.target_id for r in rep.records if r.stratum not in ("blind", "rigid_negative")}

    def _compatible_candidates(base_p: Path, cand_ps: list[Path]) -> list[Path]:
        base_ids = _non_blind_target_set(base_p)
        kept: list[Path] = []
        for cp in cand_ps:
            c_ids = _non_blind_target_set(cp)
            if c_ids != base_ids:
                cname = verified_reports[cp].solver_metadata.solver_name
                bname = verified_reports[base_p].solver_metadata.solver_name
                print(
                    f"[WARN:compare] Skipping candidate {cname} ({cp}) vs {bname}: "
                    f"target cohort mismatch ({len(c_ids)} != {len(base_ids)}).",
                    file=sys.stderr,
                )
                continue
            kept.append(cp)
        return kept

    m_global = global_holm_family_size()
    out: dict[str, Any] = {
        **_base_stamp(manifest_sha256=manifest_sha, tier=LOCKED_TIER, eval_mode=mode, seed=seed, beta=beta),
        "n_targets": len(target_ids) if target_ids is not None else len(full_tier1_ids),
        "invariance_verified": active_inv_parity,
        "global_holm_family_size": m_global,
        "paradigms": {},
    }
    if is_subset:
        out["target_subset_applied"] = True
        out["target_ids"] = list(target_ids)

    leader_name: str | None = classical_leader
    if leader_name is None:
        try:
            leader_name = detect_classical_leader(
                output_dir,
                results_dir,
                mode=mode,
                target_ids=target_ids,
                subsets_only=use_subsets_only,
                full_only=full_only_flag,
                seed=seed,
                beta=beta,
                manifest_sha256=manifest_sha,
                harness_version=HARNESS_VERSION,
                expected_invariance_passed=active_inv_parity,
            )
        except FileNotFoundError:
            leader_name = None
    out["classical_leader"] = leader_name

    fpv_path = _resolve("fpocket_volume")
    p2rank_path = _resolve("p2rank")
    leader_path = _resolve(leader_name) if leader_name else None

    for paradigm in paradigms:
        pdir = paradigm_dir_name(paradigm)
        p_result: dict[str, Any] = {"classical_leader": leader_name}

        if pdir == "classical":
            rand_path = _resolve("random_noise")
            prox_path = _resolve("naive_proximity")
            ta_names, tb_names = _classical_comparison_track_lists(extra_by_pdir.get("classical", ()))
            ta_paths = [p for s in ta_names if (p := _resolve(s)) is not None]
            tb_paths = [p for s in tb_names if (p := _resolve(s)) is not None]

            # Pass holm_family_size=None so compare_runs uses the exact comparable count
            # (never inflating m by SEED_REGIME_UNCOMPARABLE solvers), and omit invalid Track B vs Track A random_noise.
            if rand_path is not None:
                ta_rand = _compatible_candidates(rand_path, ta_paths)
                if ta_rand:
                    rep = compare_runs(
                        baseline_path=rand_path,
                        candidate_paths=ta_rand,
                        target_ids=target_ids,
                        holm_family_size=None,
                        global_holm_family_size=m_global,
                        out_json=cmp_out_dir / "classical_track_a_vs_random_noise.json",
                        seed=seed,
                    )
                    p_result["track_a_vs_random_noise"] = rep.model_dump(mode="json")
            if prox_path is not None:
                ta_prox = _compatible_candidates(prox_path, ta_paths)
                if ta_prox:
                    rep = compare_runs(
                        baseline_path=prox_path,
                        candidate_paths=ta_prox,
                        target_ids=target_ids,
                        holm_family_size=None,
                        global_holm_family_size=m_global,
                        out_json=cmp_out_dir / "classical_track_a_vs_naive_proximity.json",
                        seed=seed,
                    )
                    p_result["track_a_vs_naive_proximity"] = rep.model_dump(mode="json")
            if fpv_path is not None:
                tb_non_fpv = _compatible_candidates(fpv_path, [p for p in tb_paths if p != fpv_path])
                if tb_non_fpv:
                    rep = compare_runs(
                        baseline_path=fpv_path,
                        candidate_paths=tb_non_fpv,
                        target_ids=target_ids,
                        holm_family_size=None,
                        global_holm_family_size=m_global,
                        out_json=cmp_out_dir / "classical_track_b_vs_fpocket_volume.json",
                        seed=seed,
                    )
                    p_result["track_b_vs_fpocket_volume"] = rep.model_dump(mode="json")
            if leader_path is not None and leader_path != fpv_path:
                tb_non_leader = _compatible_candidates(leader_path, [p for p in tb_paths if p != leader_path])
                if tb_non_leader:
                    rep = compare_runs(
                        baseline_path=leader_path,
                        candidate_paths=tb_non_leader,
                        target_ids=target_ids,
                        holm_family_size=None,
                        global_holm_family_size=m_global,
                        out_json=cmp_out_dir / f"classical_track_b_vs_{leader_name}.json",
                        seed=seed,
                    )
                    p_result["track_b_vs_classical_leader"] = rep.model_dump(mode="json")

            # Quarantined PAVA-detrended ablation pairs (strictly opt-in via include_ablations=True;
            # true step-down Holm across comparable pairs via family_size=None)
            raw_detrend_pairs: list[dict[str, Any]] = []
            if include_ablations:
                for base_name, det_name in ABLATION_COMPANION_PAIRS:
                    bp = _resolve(base_name)
                    dp = _resolve(det_name)
                    if bp is not None and dp is not None and _compatible_candidates(bp, [dp]):
                        drep = compare_runs(
                            baseline_path=bp,
                            candidate_paths=[dp],
                            target_ids=target_ids,
                            holm_family_size=None,
                            global_holm_family_size=None,
                            seed=seed,
                        )
                        raw_detrend_pairs.append(drep.comparisons[0].model_dump(mode="json"))
            p_result["detrending_ablation_pairs"] = (
                _apply_stepdown_holm_to_pair_dicts(
                    raw_detrend_pairs,
                    global_m=m_global,
                    family_size=None,
                )
                if raw_detrend_pairs
                else []
            )
        else:
            p_solver_names = list(solvers_for_paradigm(pdir, include_sanity=False, include_ablations=False))
            for ext_name in extra_by_pdir.get(pdir, ()):
                if ext_name not in p_solver_names:
                    p_solver_names.append(ext_name)
            solver_paths: list[tuple[str, Path]] = []
            for s in p_solver_names:
                rp = _resolve(s)
                if rp is not None:
                    solver_paths.append((s, rp))
            cand_paths = [p for _, p in solver_paths]
            if fpv_path is not None:
                c_fpv = _compatible_candidates(fpv_path, cand_paths)
                if c_fpv:
                    rep = compare_runs(
                        baseline_path=fpv_path,
                        candidate_paths=c_fpv,
                        target_ids=target_ids,
                        holm_family_size=None,
                        global_holm_family_size=m_global,
                        out_json=cmp_out_dir / f"{pdir}_vs_fpocket_volume_full.json",
                        seed=seed,
                    )
                    p_result["vs_fpocket_volume_full"] = rep.model_dump(mode="json")
            if leader_path is not None:
                c_ldr = _compatible_candidates(leader_path, cand_paths)
                if c_ldr:
                    rep = compare_runs(
                        baseline_path=leader_path,
                        candidate_paths=c_ldr,
                        target_ids=target_ids,
                        holm_family_size=None,
                        global_holm_family_size=m_global,
                        out_json=cmp_out_dir / f"{pdir}_vs_{leader_name}_full.json",
                        seed=seed,
                    )
                    p_result["vs_classical_leader_full"] = rep.model_dump(mode="json")
            if pdir in ("deep_learning", "hybrid", "quantum") and p2rank_path is not None:
                c_p2 = _compatible_candidates(p2rank_path, cand_paths)
                if c_p2:
                    rep = compare_runs(
                        baseline_path=p2rank_path,
                        candidate_paths=c_p2,
                        target_ids=target_ids,
                        holm_family_size=None,
                        global_holm_family_size=m_global,
                        out_json=cmp_out_dir / f"{pdir}_vs_p2rank_full.json",
                        seed=seed,
                    )
                    p_result["vs_p2rank_full"] = rep.model_dump(mode="json")

            # Compute per-solver zero-leakage L2/L3 and Strict-L0 comparisons only when at least one
            # active solver in the paradigm uses external ML (pure zero-ML paradigms like quantum omit
            # verbatim duplicate zero-leakage tables).
            has_external_ml = any(verified_reports[rp].solver_metadata.uses_external_ml for _, rp in solver_paths)
            if has_external_ml:
                zl_rows: list[dict[str, Any]] = []
                s0_rows: list[dict[str, Any]] = []
                for sname, cpath in solver_paths:
                    srep = verified_reports[cpath]
                    all_tids = [r.target_id for r in srep.records]
                    if target_ids is not None:
                        allowed_tids = set(target_ids)
                        all_tids = [t for t in all_tids if t in allowed_tids]
                    all_tid_set = set(all_tids)
                    uses_ml = srep.solver_metadata.uses_external_ml
                    l2_clean = _resolve_clean_targets(sname, srep.solver_metadata, strict_l0=False)
                    l0_clean = _resolve_clean_targets(sname, srep.solver_metadata, strict_l0=True)
                    l2_tids = list(all_tids) if not uses_ml else [t for t in (l2_clean or []) if t in all_tid_set]
                    l0_tids = list(all_tids) if not uses_ml else [t for t in (l0_clean or []) if t in all_tid_set]

                    def _subset_cmp(
                        tids: list[str],
                        *,
                        cand_p: Path = cpath,
                        paradigm_key: str = pdir,
                    ) -> dict[str, Any]:
                        row_cmp: dict[str, Any] = {"n_clean": len(tids)}
                        if len(tids) < 2:
                            return row_cmp
                        if fpv_path is not None and _compatible_candidates(fpv_path, [cand_p]):
                            row_cmp["vs_fpocket_volume"] = (
                                compare_runs(
                                    baseline_path=fpv_path,
                                    candidate_paths=[cand_p],
                                    target_ids=tids,
                                    holm_family_size=None,
                                    global_holm_family_size=None,
                                    seed=seed,
                                )
                                .comparisons[0]
                                .model_dump(mode="json")
                            )
                        if leader_path is not None and _compatible_candidates(leader_path, [cand_p]):
                            row_cmp["vs_classical_leader"] = (
                                compare_runs(
                                    baseline_path=leader_path,
                                    candidate_paths=[cand_p],
                                    target_ids=tids,
                                    holm_family_size=None,
                                    global_holm_family_size=None,
                                    seed=seed,
                                )
                                .comparisons[0]
                                .model_dump(mode="json")
                            )
                        if (
                            paradigm_key in ("deep_learning", "hybrid", "quantum")
                            and p2rank_path is not None
                            and _compatible_candidates(p2rank_path, [cand_p])
                        ):
                            row_cmp["vs_p2rank"] = (
                                compare_runs(
                                    baseline_path=p2rank_path,
                                    candidate_paths=[cand_p],
                                    target_ids=tids,
                                    holm_family_size=None,
                                    global_holm_family_size=None,
                                    seed=seed,
                                )
                                .comparisons[0]
                                .model_dump(mode="json")
                            )
                        return row_cmp

                    zl_rows.append({"solver_name": sname, "uses_external_ml": uses_ml, **_subset_cmp(l2_tids)})
                    s0_rows.append({"solver_name": sname, "uses_external_ml": uses_ml, **_subset_cmp(l0_tids)})

                # Apply true step-down Holm across each baseline column of the paradigm zero-leakage tables
                for rows in (zl_rows, s0_rows):
                    for col in ("vs_fpocket_volume", "vs_classical_leader", "vs_p2rank"):
                        present_idx = [i for i, r in enumerate(rows) if isinstance(r.get(col), dict)]
                        if present_idx:
                            adjusted = _apply_stepdown_holm_to_pair_dicts(
                                [rows[i][col] for i in present_idx],
                                global_m=m_global,
                            )
                            for i, adj_comp in zip(present_idx, adjusted, strict=True):
                                rows[i][col] = adj_comp

                p_result["zero_leakage_l2_l3"] = zl_rows
                p_result["zero_leakage_strict_l0"] = s0_rows

        out["paradigms"][pdir] = p_result

    # Cross-paradigm champions head-to-head across ALL 5 CORE_PARADIGMS (incl. quantum):
    # Allow active unseeded Track A, Track B, and Track C solvers matching full provenance and
    # active_inv_parity to compete as paradigm champions, and separately track top Track C champions.
    champions: dict[str, str] = {}
    champ_paths: dict[str, Path] = {}
    track_c_champions: dict[str, str] = {}
    for pdir in CORE_PARADIGMS:
        best_s: str | None = None
        best_p: Path | None = None
        best_pr = -1.0
        best_tc_s: str | None = None
        best_tc_pr = -1.0
        cand_names = list(solvers_for_paradigm(pdir, include_sanity=False, include_ablations=False))
        for ext_name in extra_by_pdir.get(pdir, ()):
            if ext_name not in cand_names:
                cand_names.append(ext_name)
        for sname in cand_names:
            rp = _resolve(sname)
            if rp is None:
                continue
            rep = verified_reports[rp]
            meta = rep.solver_metadata
            if meta.track not in ("A", "B", "C") or meta.uses_orthosteric_seed:
                continue
            pr = _report_subset_mean_pr_auc(rep, target_ids)
            if pr is not None and pr > best_pr:
                best_pr = pr
                best_s = sname
                best_p = rp
            if meta.track == "C" and pr is not None and pr > best_tc_pr:
                best_tc_pr = pr
                best_tc_s = sname
        if best_s is not None and best_p is not None:
            champions[pdir] = best_s
            champ_paths[pdir] = best_p
        if best_tc_s is not None:
            track_c_champions[pdir] = best_tc_s

    h2h_meta: list[dict[str, str]] = []
    h2h_raw_comps: list[dict[str, Any]] = []
    champ_items = list(champions.items())
    for i in range(len(champ_items)):
        for j in range(i + 1, len(champ_items)):
            p_a, s_a = champ_items[i]
            p_b, s_b = champ_items[j]
            if not _compatible_candidates(champ_paths[p_a], [champ_paths[p_b]]):
                continue
            rep_pair = compare_runs(
                baseline_path=champ_paths[p_a],
                candidate_paths=[champ_paths[p_b]],
                target_ids=target_ids,
                holm_family_size=None,
                global_holm_family_size=None,
                seed=seed,
            )
            h2h_meta.append(
                {
                    "pair_id": f"{p_b}_vs_{p_a}",
                    "baseline_paradigm": p_a,
                    "baseline_solver": s_a,
                    "candidate_paradigm": p_b,
                    "candidate_solver": s_b,
                }
            )
            h2h_raw_comps.append(rep_pair.comparisons[0].model_dump(mode="json"))

    h2h_adj_comps = _apply_stepdown_holm_to_pair_dicts(h2h_raw_comps, global_m=m_global) if h2h_raw_comps else []
    n_comparable_pairs = sum(1 for c in h2h_adj_comps if c.get("parity_comparable"))
    h2h_rows = [
        {**meta_row, "comparison": comp_row} for meta_row, comp_row in zip(h2h_meta, h2h_adj_comps, strict=True)
    ]
    out["cross_paradigm_champions"] = {
        "champions": champions,
        "track_c_champions": track_c_champions or None,
        "family_size_m": max(1, n_comparable_pairs) if h2h_rows else 0,
        "global_holm_family_size": m_global,
        "pairs": h2h_rows,
    }
    if not is_subset:
        combined_paradigms = {**existing_paradigms, **out["paradigms"]}
        ordered_paradigms: dict[str, Any] = {}
        for pkey in CORE_PARADIGMS:
            if pkey in combined_paradigms:
                ordered_paradigms[pkey] = combined_paradigms[pkey]
        for pkey, pval in combined_paradigms.items():
            if pkey not in ordered_paradigms:
                ordered_paradigms[pkey] = pval
        out["paradigms"] = ordered_paradigms
    bundle_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def _normalize_specificity_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy ``adaptive_false_alarm_rate`` into uniform ``adaptive_far`` and strip nested record lists."""
    out = {k: v for k, v in row.items() if k not in {"per_target", "positive_records", "negative_records"}}
    if "pseudo_seed_diagnostic" in out:
        out["pseudo_seed_diagnostic"] = _compact_pseudo_seed_diagnostic(out["pseudo_seed_diagnostic"])
    if "adaptive_far" not in out and "adaptive_false_alarm_rate" in out:
        out["adaptive_far"] = out.pop("adaptive_false_alarm_rate")
    else:
        out.pop("adaptive_false_alarm_rate", None)
    if out.get("taxonomy_group") == "classical_physics":
        out["taxonomy_group"] = "classical"
    if out.get("taxonomy_group") == "quantum_propagator":
        out["taxonomy_group"] = "quantum"
    return out


def _build_distilled_solver_entry(
    rep: EvaluationRunReport,
    *,
    r2_row: dict[str, Any] | None = None,
    r3_row: dict[str, Any] | None = None,
    sp_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Distill one ``EvaluationRunReport`` via Pydantic ``evalpipe.contract.distill_solver_summary``.

    Guarantees valid ``DistilledControl2ASummary`` (true ``p_primary < 0.05`` counts and
    ``mean_patch_z_score`` cleanly separated from ``mean_residue_z_score``), lossless
    propagation of ``uses_se3_canonicalization``, ``raw_native_se3_drift``, quantum
    metadata, and invariance metrics, and compact Schema v4.0.0 serialization omitting
    permanently-``None`` optional keys via ``to_compact_dict()``.
    """
    meta = rep.solver_metadata
    sname = meta.solver_name
    zl_summary: dict[str, Any] | None = None
    if meta.uses_external_ml and rep.tier == LOCKED_TIER:
        l2_clean = _resolve_clean_targets(sname, meta, strict_l0=False)
        l0_clean = _resolve_clean_targets(sname, meta, strict_l0=True)
        evaluated_ids = {r.target_id for r in rep.records}
        zl_summary = {
            "n_l2_l3_clean": (len(set(l2_clean) & evaluated_ids) if l2_clean is not None else None),
            "n_strict_l0_clean": (len(set(l0_clean) & evaluated_ids) if l0_clean is not None else None),
        }
    r2_summary = (
        {
            "r2_compatibility": r2_row.get("r2_compatibility"),
            "r2_n_ok": r2_row.get("r2_n_ok"),
            "r2_mean_pr_auc": r2_row.get("r2_mean_pr_auc"),
            "delta_pr_auc": r2_row.get("delta_pr_auc"),
        }
        if r2_row
        else None
    )
    r3_summary = (
        {
            "r3_compatibility": r3_row.get("r3_compatibility"),
            "r3_n_ok": r3_row.get("r3_n_ok"),
            "r3_mean_pr_auc": r3_row.get("r3_mean_pr_auc"),
            "delta_pr_auc": r3_row.get("delta_pr_auc"),
        }
        if r3_row
        else None
    )
    sp_summary = (
        {
            "status": sp_row.get("status"),
            "z_spatial_sep_auroc": sp_row.get("z_spatial_sep_auroc"),
            "size_residualized_sep_auroc": sp_row.get("size_residualized_sep_auroc"),
            "h_star_annular_sep_auroc": sp_row.get("h_star_annular_sep_auroc"),
            "h_star_annular_size_residualized_sep_auroc": sp_row.get("h_star_annular_size_residualized_sep_auroc"),
            "z_spatial_annular_sep_auroc": sp_row.get("z_spatial_annular_sep_auroc"),
            "adaptive_far": sp_row.get("adaptive_far"),
            "n_false_alarms": sp_row.get("n_false_alarms"),
            "adaptive_far_annular": sp_row.get("adaptive_far_annular"),
            "n_false_alarms_annular": sp_row.get("n_false_alarms_annular"),
        }
        if sp_row
        else None
    )

    distilled: DistilledSolverSummary = distill_solver_summary(
        rep,
        zero_leakage_summary=zl_summary,
        r1_to_r2_summary=r2_summary,
        r1_to_r3_summary=r3_summary,
        specificity_summary=sp_summary,
    )
    return distilled.to_compact_dict()


def _build_distilled_specificity_row(
    sname: str,
    raw_row: dict[str, Any],
    rep: EvaluationRunReport,
    *,
    n_spatial_permutations: int,
) -> DistilledSpecificitySolverRow | None:
    """Validate and normalize one specificity calibration row into ``DistilledSpecificitySolverRow``."""
    norm = _normalize_specificity_row(raw_row)
    meta = rep.solver_metadata
    allowed_fields = set(DistilledSpecificitySolverRow.model_fields)
    payload: dict[str, Any] = {k: v for k, v in norm.items() if k in allowed_fields}
    payload["solver_name"] = sname
    payload.setdefault("taxonomy_group", meta.taxonomy_group)
    if payload.get("hybrid_subtype") is None and meta.hybrid_subtype is not None:
        payload["hybrid_subtype"] = meta.hybrid_subtype
    payload.setdefault("track", meta.track)
    payload.setdefault("uses_orthosteric_seed", meta.uses_orthosteric_seed)
    payload.setdefault("n_spatial_permutations", int(n_spatial_permutations))
    try:
        return DistilledSpecificitySolverRow.model_validate(payload)
    except (ValueError, TypeError) as exc:
        print(
            f"[WARN:distill] Skipping malformed specificity calibration row for {sname!r}: {exc}",
            file=sys.stderr,
        )
        return None


def distill_compact_results(
    paradigms: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    include_ablations: bool = False,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    n_spatial_permutations: int = DEFAULT_N_SPATIAL_PERMUTATIONS,
    verify_invariance: bool | None = None,
    allow_dirty: bool = False,
    extra_solvers: list[str] | None = None,
) -> dict[str, int]:
    """Distill Pydantic-validated Schema v4.0.0 ``<= 256 KB`` panel-separated result ledgers."""
    with _scoped_external_solvers(extra_solvers):
        return _distill_compact_results_scoped(
            paradigms,
            output_dir=output_dir,
            results_dir=results_dir,
            include_ablations=include_ablations,
            mode=mode,
            seed=seed,
            beta=beta,
            n_spatial_permutations=n_spatial_permutations,
            verify_invariance=verify_invariance,
            allow_dirty=allow_dirty,
        )


def _distill_compact_results_scoped(
    paradigms: list[str],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    include_ablations: bool = False,
    mode: Literal["fast", "full"] = "full",
    seed: int = DEFAULT_SEED,
    beta: float = DEFAULT_BETA,
    n_spatial_permutations: int = DEFAULT_N_SPATIAL_PERMUTATIONS,
    verify_invariance: bool | None = None,
    allow_dirty: bool = False,
) -> dict[str, int]:
    """Inner distillation implementation executed under scoped external solver bindings."""
    commit_sha = _git_commit_sha()
    sha_clean = commit_sha.strip() if isinstance(commit_sha, str) else ""
    if not allow_dirty:
        if ALLOW_DIRTY_GIT_SHA_RE.match(sha_clean) and sha_clean.endswith("-dirty"):
            raise RuntimeError(
                f"Refusing to distill compact results from a dirty Git working tree ({commit_sha}). "
                "Commit or stash changes first so ledgers carry clean commit provenance, "
                "or pass --allow-dirty (allow_dirty=True) to stamp explicit '-dirty' provenance."
            )
        if not CLEAN_GIT_SHA_RE.match(sha_clean):
            raise RuntimeError(
                f"Refusing to distill compact results with invalid or unknown git_commit_sha ({commit_sha!r}; "
                "expected clean lowercase hex SHA matching '^[0-9a-f]{7,40}$')."
            )
    elif not ALLOW_DIRTY_GIT_SHA_RE.match(sha_clean):
        raise RuntimeError(
            f"Refusing to distill compact results with invalid or unknown git_commit_sha ({commit_sha!r}; "
            "even with --allow-dirty, a valid Git HEAD hex SHA matching '^[0-9a-f]{7,40}(-dirty)?$' is required)."
        )
    commit_sha = sha_clean
    stamp_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, LOCKED_TIER)
    rn_manifest, rn_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, RIGID_NEG_TIER)
    tier1_ids = [e.target_id for e in manifest.entries]
    pos_ids = [
        e.target_id
        for e in manifest.entries
        if e.stratum not in ("blind", "rigid_negative") and len(e.allosteric_residues) > 0
    ]
    rn_ids = [e.target_id for e in rn_manifest.entries]
    expected_n_t1 = len(tier1_ids)
    expected_n_pos = len(pos_ids)
    expected_n_neg = len(rn_ids)
    results_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}

    def _safe_rows(data: dict[str, Any], label: str, path: Path) -> list[Any]:
        if "solvers" not in data:
            return []
        raw = data.get("solvers")
        if not isinstance(raw, list):
            print(
                f"[WARN:distill] Skipping malformed {label} 'solvers' field "
                f"(expected list, got {type(raw).__name__}) in {path}.",
                file=sys.stderr,
            )
            return []
        return raw

    def _safe_compact_report(
        raw_rep: Any,
        *,
        label: str,
        expected_n_paired: int | None = None,
        expected_baseline_name: str | None = None,
        allowed_candidate_names: set[str] | frozenset[str] | None = None,
    ) -> DistilledComparisonReport | None:
        if not isinstance(raw_rep, (ComparisonReport, dict)):
            print(
                f"[WARN:distill] Skipping malformed comparison report '{label}' "
                f"(expected dict, got {type(raw_rep).__name__}).",
                file=sys.stderr,
            )
            return None
        try:
            compacted = _compact_compare_report(raw_rep)
        except (ValueError, KeyError, TypeError) as exc:
            print(
                f"[WARN:distill] Skipping malformed comparison report '{label}': {exc}",
                file=sys.stderr,
            )
            return None
        comps = compacted.get("comparisons")
        if expected_n_paired is not None or expected_baseline_name is not None or allowed_candidate_names is not None:
            if not isinstance(comps, list) or not comps:
                print(
                    f"[WARN:distill] Skipping empty comparison report '{label}'.",
                    file=sys.stderr,
                )
                return None
        if isinstance(comps, list):
            seen_candidates: set[str] = set()
            dup_candidates: list[str] = []
            for c in comps:
                cname = c.get("candidate_name") if isinstance(c, dict) else None
                if not isinstance(cname, str) or not cname:
                    print(
                        f"[WARN:distill] Skipping comparison report '{label}': invalid candidate_name {cname!r}.",
                        file=sys.stderr,
                    )
                    return None
                if cname in seen_candidates:
                    dup_candidates.append(cname)
                seen_candidates.add(cname)
            if dup_candidates:
                print(
                    f"[WARN:distill] Skipping comparison report '{label}': "
                    f"duplicate candidate_name(s) {dup_candidates!r}.",
                    file=sys.stderr,
                )
                return None
        if expected_n_paired is not None:
            bad_n = [
                c.get("n_paired_targets") if isinstance(c, dict) else None
                for c in comps
                if not isinstance(c, dict) or _strict_int(c.get("n_paired_targets")) != expected_n_paired
            ]
            if bad_n:
                print(
                    f"[WARN:distill] Skipping comparison report '{label}': "
                    f"n_paired_targets mismatch (got {bad_n}, expected {expected_n_paired}).",
                    file=sys.stderr,
                )
                return None
        if expected_baseline_name is not None:
            rep_base = compacted.get("baseline_solver")
            bad_bases = [
                c.get("baseline_name") if isinstance(c, dict) else None
                for c in comps
                if not isinstance(c, dict) or c.get("baseline_name") != expected_baseline_name
            ]
            if rep_base != expected_baseline_name or bad_bases:
                print(
                    f"[WARN:distill] Skipping comparison report '{label}': "
                    f"baseline identity mismatch (report={rep_base!r}, entries={bad_bases!r}, "
                    f"expected={expected_baseline_name!r}).",
                    file=sys.stderr,
                )
                return None
        if allowed_candidate_names is not None:
            bad_cands = [
                c.get("candidate_name") if isinstance(c, dict) else None
                for c in comps
                if not isinstance(c, dict)
                or c.get("candidate_name") not in allowed_candidate_names
                or c.get("candidate_name") == c.get("baseline_name")
            ]
            if bad_cands:
                print(
                    f"[WARN:distill] Skipping comparison report '{label}': "
                    f"unauthorized candidate_name(s) {bad_cands!r}.",
                    file=sys.stderr,
                )
                return None
        return DistilledComparisonReport.model_validate(compacted)

    def _safe_compact_entry(
        raw_entry: Any,
        *,
        label: str,
        expected_n_paired: int | None = None,
        expected_baseline_name: str | None = None,
        expected_candidate_name: str | None = None,
        allowed_candidate_names: set[str] | frozenset[str] | None = None,
    ) -> DistilledComparisonEntry | None:
        if raw_entry is None:
            return None
        if not isinstance(raw_entry, (PairwiseComparisonResult, dict)):
            print(
                f"[WARN:distill] Skipping malformed comparison entry '{label}' "
                f"(expected dict, got {type(raw_entry).__name__}).",
                file=sys.stderr,
            )
            return None
        try:
            compacted = _compact_comparison_entry(raw_entry)
        except (ValueError, KeyError, TypeError) as exc:
            print(
                f"[WARN:distill] Skipping malformed comparison entry '{label}': {exc}",
                file=sys.stderr,
            )
            return None
        if compacted is None:
            return None
        if expected_n_paired is not None:
            got_n = _strict_int(compacted.get("n_paired_targets"))
            if got_n != expected_n_paired:
                print(
                    f"[WARN:distill] Skipping comparison entry '{label}': "
                    f"n_paired_targets={compacted.get('n_paired_targets')!r} != expected {expected_n_paired}.",
                    file=sys.stderr,
                )
                return None
        if expected_baseline_name is not None and compacted.get("baseline_name") != expected_baseline_name:
            print(
                f"[WARN:distill] Skipping comparison entry '{label}': "
                f"baseline_name={compacted.get('baseline_name')!r} != expected {expected_baseline_name!r}.",
                file=sys.stderr,
            )
            return None
        if expected_candidate_name is not None and compacted.get("candidate_name") != expected_candidate_name:
            print(
                f"[WARN:distill] Skipping comparison entry '{label}': "
                f"candidate_name={compacted.get('candidate_name')!r} != expected {expected_candidate_name!r}.",
                file=sys.stderr,
            )
            return None
        if allowed_candidate_names is not None and compacted.get("candidate_name") not in allowed_candidate_names:
            print(
                f"[WARN:distill] Skipping comparison entry '{label}': "
                f"unauthorized candidate_name={compacted.get('candidate_name')!r}.",
                file=sys.stderr,
            )
            return None
        if expected_baseline_name is not None and compacted.get("candidate_name") == compacted.get("baseline_name"):
            print(
                f"[WARN:distill] Skipping self-comparison entry '{label}': "
                f"candidate_name == baseline_name ({compacted.get('baseline_name')!r}).",
                file=sys.stderr,
            )
            return None
        return DistilledComparisonEntry.model_validate(compacted)

    primary_bundle_path = comparisons_bundle_path(output_dir, mode=mode, is_subset=False)
    legacy_bundle_path = unified_dir(output_dir) / "comparisons_bundle.json"
    comp_bundle: dict[str, Any] = {}
    bundle_candidates: list[Path] = [primary_bundle_path]
    if legacy_bundle_path != primary_bundle_path:
        bundle_candidates.append(legacy_bundle_path)
    for cand_bundle_path in bundle_candidates:
        loaded_bundle = _load_verified_aggregate(
            cand_bundle_path,
            expected_eval_mode=mode,
            expected_seed=seed,
            expected_beta=beta,
            expected_manifest_sha256=manifest_sha,
            expected_harness_version=HARNESS_VERSION,
            expected_invariance_verified=verify_invariance,
            expected_n_targets=expected_n_t1,
            warn_tag="distill",
        )
        if loaded_bundle is not None:
            comp_bundle = loaded_bundle
            break
    raw_bundle_paradigms = comp_bundle.get("paradigms")
    if raw_bundle_paradigms is not None and not isinstance(raw_bundle_paradigms, dict):
        print(
            f"[WARN:distill] Skipping malformed comparisons_bundle 'paradigms' field "
            f"(expected dict, got {type(raw_bundle_paradigms).__name__}).",
            file=sys.stderr,
        )
        bundle_paradigms: dict[str, Any] = {}
    else:
        bundle_paradigms = raw_bundle_paradigms or {}
    m_global = global_holm_family_size()

    kinase_manifest = None
    kinase_sha = ""
    kinase_ids: list[str] = []
    try:
        kinase_manifest, kinase_sha, _ = _load_and_verify_tier_manifest(REPO_ROOT, AUX_KINASE_TIER)
        kinase_ids = [e.target_id for e in kinase_manifest.entries]
    except FileNotFoundError:
        kinase_manifest = None

    for paradigm in paradigms:
        pdir = paradigm_dir_name(paradigm)
        ext_pdir_names = list(_external_bindings_for_paradigm(pdir))
        active_solver_order = list(
            dict.fromkeys(
                [
                    *solvers_for_paradigm(pdir, include_sanity=(pdir == "classical"), include_ablations=False),
                    *ext_pdir_names,
                ]
            )
        )
        active_reports: dict[str, EvaluationRunReport] = {}
        for s in active_solver_order:
            rep = _load_verified_run_report(
                run_report_path(output_dir, s, mode),
                expected_tier=LOCKED_TIER,
                expected_eval_mode=mode,
                expected_seed=seed,
                expected_beta=beta,
                expected_manifest_sha256=manifest_sha,
                expected_harness_version=HARNESS_VERSION,
                expected_solver_name=s,
                expected_target_ids=tier1_ids,
                expected_invariance_passed=verify_invariance,
                warn_tag="distill",
            )
            if rep is not None:
                active_reports[s] = rep

        ablation_reports: dict[str, EvaluationRunReport] = {}
        if include_ablations:
            for s in solvers_for_paradigm(pdir, include_sanity=False, include_ablations=True):
                if not is_ablation_solver(s):
                    continue
                rep = _load_verified_run_report(
                    run_report_path(output_dir, s, mode),
                    expected_tier=LOCKED_TIER,
                    expected_eval_mode=mode,
                    expected_seed=seed,
                    expected_beta=beta,
                    expected_manifest_sha256=manifest_sha,
                    expected_harness_version=HARNESS_VERSION,
                    expected_solver_name=s,
                    expected_target_ids=tier1_ids,
                    expected_invariance_passed=verify_invariance,
                    warn_tag="distill",
                )
                if rep is not None:
                    ablation_reports[s] = rep

        if active_reports or ablation_reports:
            r3_path = ablation_report_path(output_dir, pdir, "r1_to_r3")
            r2_path = ablation_report_path(output_dir, pdir, "r1_to_r2")
            sp_path = specificity_summary_path(output_dir, pdir)
            r3_data = (
                _load_verified_aggregate(
                    r3_path,
                    expected_eval_mode=mode,
                    expected_seed=seed,
                    expected_beta=beta,
                    expected_manifest_sha256=manifest_sha,
                    expected_harness_version=HARNESS_VERSION,
                    expected_n_targets=expected_n_t1,
                    warn_tag="distill",
                )
                or {}
            )
            r2_data = (
                _load_verified_aggregate(
                    r2_path,
                    expected_eval_mode=mode,
                    expected_seed=seed,
                    expected_beta=beta,
                    expected_manifest_sha256=manifest_sha,
                    expected_harness_version=HARNESS_VERSION,
                    expected_n_targets=expected_n_t1,
                    warn_tag="distill",
                )
                or {}
            )
            sp_data = (
                _load_verified_aggregate(
                    sp_path,
                    expected_eval_mode="full",
                    expected_seed=seed,
                    expected_beta=beta,
                    expected_manifest_sha256=rn_sha,
                    expected_harness_version=HARNESS_VERSION,
                    expected_positive_manifest_sha256=manifest_sha,
                    expected_n_spatial_permutations=n_spatial_permutations,
                    warn_tag="distill",
                )
                or {}
            )

            canonical_pdir_order = list(
                dict.fromkeys(
                    [
                        *solvers_for_paradigm(pdir, include_sanity=(pdir == "classical"), include_ablations=True),
                        *ext_pdir_names,
                    ]
                )
            )
            canonical_pdir_set = set(canonical_pdir_order)

            r2_by_solver = {
                r["solver_name"]: r
                for r in _safe_rows(r2_data, "r1_to_r2", r2_path)
                if isinstance(r, dict)
                and isinstance(r.get("solver_name"), str)
                and r["solver_name"] in canonical_pdir_set
                and (r.get("n_targets_total") is None or _strict_int(r["n_targets_total"]) == expected_n_t1)
            }
            r3_by_solver = {
                r["solver_name"]: r
                for r in _safe_rows(r3_data, "r1_to_r3", r3_path)
                if isinstance(r, dict)
                and isinstance(r.get("solver_name"), str)
                and r["solver_name"] in canonical_pdir_set
                and (r.get("n_targets_total") is None or _strict_int(r["n_targets_total"]) == expected_n_t1)
            }
            sp_by_solver = {
                r["solver_name"]: _normalize_specificity_row(r)
                for r in _safe_rows(sp_data, "specificity", sp_path)
                if isinstance(r, dict)
                and isinstance(r.get("solver_name"), str)
                and r["solver_name"] in canonical_pdir_set
                and (r.get("n_positive_total") is None or _strict_int(r["n_positive_total"]) == expected_n_pos)
                and (r.get("n_negative_total") is None or _strict_int(r["n_negative_total"]) == expected_n_neg)
                and (
                    r.get("n_spatial_permutations") is None
                    or _strict_int(r["n_spatial_permutations"]) == n_spatial_permutations
                )
            }
            sp_fallback_order = list(
                dict.fromkeys(
                    [
                        *solvers_for_paradigm(
                            pdir,
                            include_sanity=(pdir == "classical"),
                            include_ablations=include_ablations,
                        ),
                        *ext_pdir_names,
                    ]
                )
            )
            for sname in sp_fallback_order:
                if sname in sp_by_solver:
                    continue
                if sname not in active_reports and sname not in ablation_reports:
                    continue
                per_sp = specificity_report_path(output_dir, sname)
                if not per_sp.exists():
                    continue
                try:
                    srep = _load_strict_model_json(per_sp, SpecificityReport)
                except (OSError, json.JSONDecodeError, ValueError):
                    continue
                if _is_complete_specificity_report(
                    srep,
                    expected_n_pos=expected_n_pos,
                    expected_n_neg=expected_n_neg,
                    expected_pos_target_ids=pos_ids,
                    expected_neg_target_ids=rn_ids,
                    seed=seed,
                    beta=beta,
                    n_spatial_permutations=n_spatial_permutations,
                    expected_positive_tier=LOCKED_TIER,
                    expected_negative_tier=RIGID_NEG_TIER,
                    expected_solver_name=sname,
                    expected_positive_manifest_sha256=manifest_sha,
                    expected_negative_manifest_sha256=rn_sha,
                    expected_harness_version=HARNESS_VERSION,
                ):
                    sp_by_solver[sname] = _normalize_specificity_row(
                        _specificity_report_to_summary_row(
                            sname,
                            srep,
                            wall_sec=_specificity_report_runtime_sec(srep),
                        )
                    )
            sp_by_solver = {s: sp_by_solver[s] for s in canonical_pdir_order if s in sp_by_solver}

            base_hdr = {
                **_base_stamp(
                    manifest_sha256=manifest_sha,
                    tier=LOCKED_TIER,
                    eval_mode=mode,
                    seed=seed,
                    beta=beta,
                    git_commit_sha=commit_sha,
                    timestamp_utc=stamp_utc,
                ),
                "taxonomy_group": pdir,
                "n_targets": expected_n_t1,
                "global_holm_family_size": m_global,
            }

            solver_entries: dict[str, Any] = {}
            for sname, rep in active_reports.items():
                solver_entries[sname] = _build_distilled_solver_entry(
                    rep,
                    r2_row=r2_by_solver.get(sname),
                    r3_row=r3_by_solver.get(sname),
                    sp_row=sp_by_solver.get(sname),
                )

            summary_payload: dict[str, Any] = {
                **base_hdr,
                "n_solvers": len(solver_entries),
                "solvers": solver_entries,
            }
            if ablation_reports:
                abl_entries: dict[str, Any] = {}
                for sname, rep in ablation_reports.items():
                    abl_entries[sname] = _build_distilled_solver_entry(
                        rep,
                        r2_row=r2_by_solver.get(sname),
                        r3_row=r3_by_solver.get(sname),
                        sp_row=sp_by_solver.get(sname),
                    )
                summary_payload["n_ablation_solvers"] = len(abl_entries)
                summary_payload["ablation_solvers"] = abl_entries

            summary_path = results_dir / f"{pdir}_tier1_summary.json"
            written[summary_path.name] = _write_compact_json(summary_path, summary_payload)

            # Schema v4.0.0: <paradigm>_tier1_ablations.json strictly holds R1->R2 and R1->R3
            # resolution-degradation ablations (active solvers separated from quarantined ablations).
            r2_active_rows = [r for s, r in r2_by_solver.items() if s in active_reports]
            r3_active_rows = [r for s, r in r3_by_solver.items() if s in active_reports]
            abl_payload: dict[str, Any] = {
                **base_hdr,
                "r1_to_r2_ablation": r2_active_rows,
                "r1_to_r3_ablation": r3_active_rows,
            }
            if include_ablations:
                r2_abl_rows = [r for s, r in r2_by_solver.items() if s in ablation_reports]
                r3_abl_rows = [r for s, r in r3_by_solver.items() if s in ablation_reports]
                if r2_abl_rows or r3_abl_rows:
                    abl_payload["ablation_solvers"] = {
                        "r1_to_r2_ablation": r2_abl_rows,
                        "r1_to_r3_ablation": r3_abl_rows,
                    }
            abl_path = results_dir / f"{pdir}_tier1_ablations.json"
            written[abl_path.name] = _write_compact_json(abl_path, abl_payload)

            # Schema v4.0.0: dedicated <paradigm>_aux_rigid_specificity.json panel validated via
            # DistilledSpecificityPanelReport + to_compact_dict().
            sp_active_models: list[DistilledSpecificitySolverRow] = []
            for s, r in sp_by_solver.items():
                if s not in active_reports:
                    continue
                row_model = _build_distilled_specificity_row(
                    s, r, active_reports[s], n_spatial_permutations=n_spatial_permutations
                )
                if row_model is not None:
                    sp_active_models.append(row_model)

            sp_abl_models: list[DistilledSpecificitySolverRow] = []
            if include_ablations:
                for s, r in sp_by_solver.items():
                    if s not in ablation_reports:
                        continue
                    row_model = _build_distilled_specificity_row(
                        s, r, ablation_reports[s], n_spatial_permutations=n_spatial_permutations
                    )
                    if row_model is not None:
                        sp_abl_models.append(row_model)

            sp_panel = DistilledSpecificityPanelReport(
                schema_version=SCHEMA_VERSION,
                harness_version=HARNESS_VERSION,
                protocol_version=PROTOCOL_VERSION,
                dataset_version=DATASET_VERSION,
                dataset_tier=RIGID_NEG_TIER,
                manifest_sha256=rn_sha,
                git_commit_sha=commit_sha,
                timestamp_utc=stamp_utc,
                eval_mode="full",
                seed=int(seed),
                beta=float(beta),
                positive_tier=LOCKED_TIER,
                positive_manifest_sha256=manifest_sha,
                taxonomy_group=pdir,  # type: ignore[arg-type]
                n_positive_targets=expected_n_pos,
                n_negative_targets=expected_n_neg,
                n_spatial_permutations=int(n_spatial_permutations),
                n_solvers=len(sp_active_models),
                solvers=sp_active_models,
                ablation_solvers=sp_abl_models if (include_ablations and sp_abl_models) else None,
            )
            sp_panel_path = results_dir / f"{pdir}_aux_rigid_specificity.json"
            written[sp_panel_path.name] = _write_compact_json(sp_panel_path, sp_panel.to_compact_dict())

            # Paradigm comparisons: Schema v4.0.0 uniform top-level `families` across ALL 5 paradigms,
            # validated via DistilledParadigmComparisonsReport & DistilledLeakageComparisonReport.
            p_comp = bundle_paradigms.get(pdir)
            if p_comp is not None and not isinstance(p_comp, dict):
                print(
                    f"[WARN:distill] Skipping malformed comparisons_bundle entry for paradigm {pdir!r} "
                    f"(expected dict, got {type(p_comp).__name__}).",
                    file=sys.stderr,
                )
                p_comp = None
            if isinstance(p_comp, dict) and p_comp:
                p_leader = _infer_paradigm_classical_leader(
                    p_comp,
                    fallback_leader=comp_bundle.get("classical_leader"),
                )
                ta_list, tb_list = _classical_comparison_track_lists()
                classical_ta_set = set(ta_list)
                classical_tb_set = set(tb_list)
                valid_p_leader: str | None = None
                if isinstance(p_leader, str):
                    try:
                        valid_p_leader = validate_classical_leader(p_leader)
                    except ValueError:
                        valid_p_leader = None
                families_models: dict[str, DistilledComparisonReport] = {}
                det_pair_models: list[DistilledComparisonEntry] | None = None
                leak_ref: str | None = None
                write_comp_file = False

                if pdir == "classical":
                    classical_fam_specs: tuple[tuple[str, str | None, set[str]], ...] = (
                        ("track_a_vs_random_noise", "random_noise", classical_ta_set),
                        ("track_a_vs_naive_proximity", "naive_proximity", classical_ta_set),
                        ("track_b_vs_fpocket_volume", "fpocket_volume", classical_tb_set),
                        ("track_b_vs_classical_leader", valid_p_leader, classical_tb_set),
                    )
                    for fam_key, exp_base, allowed_cands in classical_fam_specs:
                        if fam_key in p_comp:
                            if exp_base is None:
                                print(
                                    f"[WARN:distill] Skipping comparison report 'classical.{fam_key}': "
                                    f"invalid classical_leader={p_leader!r}.",
                                    file=sys.stderr,
                                )
                                continue
                            compacted_fam = _safe_compact_report(
                                p_comp[fam_key],
                                label=f"classical.{fam_key}",
                                expected_n_paired=expected_n_t1,
                                expected_baseline_name=exp_base,
                                allowed_candidate_names=allowed_cands,
                            )
                            if compacted_fam is not None:
                                families_models[fam_key] = compacted_fam
                    det_pairs: list[DistilledComparisonEntry] = []
                    allowed_ablation_pairs = set(ABLATION_COMPANION_PAIRS)
                    if include_ablations:
                        raw_det = p_comp.get("detrending_ablation_pairs", [])
                        if isinstance(raw_det, list):
                            for idx, c in enumerate(raw_det):
                                compacted_det = _safe_compact_entry(
                                    c,
                                    label=f"classical.detrending_ablation_pairs[{idx}]",
                                    expected_n_paired=expected_n_t1,
                                )
                                if compacted_det is not None:
                                    pair_id_tuple = (
                                        compacted_det.baseline_name,
                                        compacted_det.candidate_name,
                                    )
                                    if pair_id_tuple not in allowed_ablation_pairs:
                                        print(
                                            f"[WARN:distill] Skipping comparison entry "
                                            f"'classical.detrending_ablation_pairs[{idx}]': "
                                            f"unexpected ablation pair {pair_id_tuple!r}.",
                                            file=sys.stderr,
                                        )
                                        continue
                                    det_pairs.append(compacted_det)
                        else:
                            print(
                                f"[WARN:distill] Skipping malformed 'detrending_ablation_pairs' "
                                f"(expected list, got {type(raw_det).__name__}).",
                                file=sys.stderr,
                            )
                    det_pair_models = det_pairs
                    write_comp_file = bool(families_models or det_pairs)
                else:
                    pdir_active_set = set(
                        solvers_for_paradigm(pdir, include_sanity=False, include_ablations=False)
                    ) | set(ext_pdir_names)
                    full_key_specs: tuple[tuple[str, str | None], ...] = (
                        ("vs_fpocket_volume_full", "fpocket_volume"),
                        ("vs_classical_leader_full", valid_p_leader),
                        *((("vs_p2rank_full", "p2rank"),) if pdir in ("deep_learning", "hybrid", "quantum") else ()),
                    )
                    had_full_keys = any(k in p_comp for k, _ in full_key_specs)
                    for key, exp_base in full_key_specs:
                        if key in p_comp:
                            if exp_base is None:
                                print(
                                    f"[WARN:distill] Skipping comparison report '{pdir}.{key}': "
                                    f"invalid classical_leader={p_leader!r}.",
                                    file=sys.stderr,
                                )
                                continue
                            compacted_rep = _safe_compact_report(
                                p_comp[key],
                                label=f"{pdir}.{key}",
                                expected_n_paired=expected_n_t1,
                                expected_baseline_name=exp_base,
                                allowed_candidate_names=pdir_active_set,
                            )
                            if compacted_rep is not None:
                                families_models[key] = compacted_rep

                    is_ml_bearing = any(rep.solver_metadata.uses_external_ml for rep in active_reports.values())

                    def _compact_zl(
                        rows: Any,
                        *,
                        zl_label: str,
                        paradigm_key: str = pdir,
                        allowed_solvers: set[str] = pdir_active_set,
                        leader_baseline: str | None = valid_p_leader,
                    ) -> list[DistilledZeroLeakageRow]:
                        if rows is None:
                            return []
                        if not isinstance(rows, list):
                            print(
                                f"[WARN:distill] Skipping malformed '{paradigm_key}.{zl_label}' "
                                f"(expected list, got {type(rows).__name__}).",
                                file=sys.stderr,
                            )
                            return []
                        out_rows: list[DistilledZeroLeakageRow] = []
                        seen_zl_solvers: set[str] = set()
                        col_baselines: dict[str, str | None] = {
                            "vs_fpocket_volume": "fpocket_volume",
                            "vs_classical_leader": leader_baseline,
                            "vs_p2rank": "p2rank" if paradigm_key != "traditional_ml" else None,
                        }
                        for idx, r in enumerate(rows):
                            if not isinstance(r, dict) or not isinstance(r.get("solver_name"), str):
                                print(
                                    f"[WARN:distill] Skipping malformed '{paradigm_key}.{zl_label}[{idx}]'.",
                                    file=sys.stderr,
                                )
                                continue
                            sname_zl = r["solver_name"]
                            if sname_zl not in allowed_solvers:
                                print(
                                    f"[WARN:distill] Skipping out-of-paradigm solver {sname_zl!r} "
                                    f"in '{paradigm_key}.{zl_label}[{idx}]'.",
                                    file=sys.stderr,
                                )
                                continue
                            if sname_zl in seen_zl_solvers:
                                print(
                                    f"[WARN:distill] Skipping duplicate solver_name {sname_zl!r} "
                                    f"in '{paradigm_key}.{zl_label}[{idx}]'.",
                                    file=sys.stderr,
                                )
                                continue
                            seen_zl_solvers.add(sname_zl)
                            uses_ml_raw = r.get("uses_external_ml")
                            if not isinstance(uses_ml_raw, bool):
                                print(
                                    f"[WARN:distill] Skipping '{paradigm_key}.{zl_label}.{sname_zl}': "
                                    f"uses_external_ml must be bool (got {uses_ml_raw!r}).",
                                    file=sys.stderr,
                                )
                                continue
                            n_clean_int = _strict_int(r.get("n_clean"))
                            if n_clean_int is None or n_clean_int < 0 or n_clean_int > expected_n_t1:
                                print(
                                    f"[WARN:distill] Skipping '{paradigm_key}.{zl_label}.{sname_zl}': "
                                    f"invalid n_clean={r.get('n_clean')!r}.",
                                    file=sys.stderr,
                                )
                                continue
                            exp_n_paired: int | None = n_clean_int if n_clean_int >= 2 else None
                            raw_vs = {
                                col: r.get(col) for col in ("vs_fpocket_volume", "vs_classical_leader", "vs_p2rank")
                            }
                            if n_clean_int < 2 and any(val is not None for val in raw_vs.values()):
                                print(
                                    f"[WARN:distill] Skipping '{paradigm_key}.{zl_label}.{sname_zl}': "
                                    f"unexpected comparison entry when n_clean={n_clean_int} < 2.",
                                    file=sys.stderr,
                                )
                                continue
                            compacted_vs: dict[str, DistilledComparisonEntry | None] = {}
                            for col, val in raw_vs.items():
                                exp_col_base = col_baselines[col]
                                if val is not None and exp_col_base is None:
                                    print(
                                        f"[WARN:distill] Skipping comparison entry "
                                        f"'{paradigm_key}.{zl_label}.{sname_zl}.{col}': "
                                        "baseline unavailable or invalid.",
                                        file=sys.stderr,
                                    )
                                    compacted_vs[col] = None
                                    continue
                                compacted_vs[col] = _safe_compact_entry(
                                    val,
                                    label=f"{paradigm_key}.{zl_label}.{sname_zl}.{col}",
                                    expected_n_paired=exp_n_paired,
                                    expected_baseline_name=exp_col_base,
                                    expected_candidate_name=sname_zl,
                                )
                            if n_clean_int >= 2 and all(compacted_vs[col] is None for col in compacted_vs):
                                print(
                                    f"[WARN:distill] Skipping '{paradigm_key}.{zl_label}.{sname_zl}': "
                                    "no valid comparison entries for n_clean >= 2.",
                                    file=sys.stderr,
                                )
                                continue
                            out_rows.append(
                                DistilledZeroLeakageRow(
                                    solver_name=sname_zl,
                                    uses_external_ml=uses_ml_raw,
                                    n_clean=n_clean_int,
                                    vs_fpocket_volume=compacted_vs["vs_fpocket_volume"],
                                    vs_classical_leader=compacted_vs["vs_classical_leader"],
                                    vs_p2rank=compacted_vs["vs_p2rank"],
                                )
                            )
                        return out_rows

                    if is_ml_bearing:
                        zl_l2_models = _compact_zl(p_comp.get("zero_leakage_l2_l3"), zl_label="zero_leakage_l2_l3")
                        zl_l0_models = _compact_zl(
                            p_comp.get("zero_leakage_strict_l0"), zl_label="zero_leakage_strict_l0"
                        )
                        write_comp_file = (
                            len(families_models) > 0 if had_full_keys else bool(zl_l2_models or zl_l0_models)
                        )
                        if write_comp_file:
                            leak_fname = f"{pdir}_tier1_leakage_comparisons.json"
                            leak_model = DistilledLeakageComparisonReport(
                                schema_version=SCHEMA_VERSION,
                                harness_version=HARNESS_VERSION,
                                protocol_version=PROTOCOL_VERSION,
                                dataset_version=DATASET_VERSION,
                                dataset_tier=LOCKED_TIER,
                                manifest_sha256=manifest_sha,
                                git_commit_sha=commit_sha,
                                timestamp_utc=stamp_utc,
                                eval_mode=mode,
                                seed=int(seed),
                                beta=float(beta),
                                taxonomy_group=pdir,  # type: ignore[arg-type]
                                n_targets=expected_n_t1,
                                global_holm_family_size=m_global,
                                classical_leader=valid_p_leader,
                                zero_leakage_l2_l3=zl_l2_models,
                                zero_leakage_strict_l0=zl_l0_models,
                            )
                            leak_path = results_dir / leak_fname
                            written[leak_path.name] = _write_compact_json(leak_path, leak_model.to_compact_dict())
                            leak_ref = leak_fname
                    else:
                        # Pure zero-ML paradigm (e.g. quantum): omit zero_leakage_* entirely.
                        write_comp_file = len(families_models) > 0

                if write_comp_file:
                    comp_model = DistilledParadigmComparisonsReport(
                        schema_version=SCHEMA_VERSION,
                        harness_version=HARNESS_VERSION,
                        protocol_version=PROTOCOL_VERSION,
                        dataset_version=DATASET_VERSION,
                        dataset_tier=LOCKED_TIER,
                        manifest_sha256=manifest_sha,
                        git_commit_sha=commit_sha,
                        timestamp_utc=stamp_utc,
                        eval_mode=mode,
                        seed=int(seed),
                        beta=float(beta),
                        taxonomy_group=pdir,  # type: ignore[arg-type]
                        n_targets=expected_n_t1,
                        global_holm_family_size=m_global,
                        classical_leader=valid_p_leader,
                        families=families_models,
                        detrending_ablation_pairs=det_pair_models,
                        zero_leakage_comparisons_ref=leak_ref,
                    )
                    comp_path = results_dir / f"{pdir}_tier1_comparisons.json"
                    written[comp_path.name] = _write_compact_json(comp_path, comp_model.to_compact_dict())

        # Auxiliary kinase cohort distillation (aux_kinase_allostery) when present
        if kinase_manifest is not None:
            kinase_active_reports: dict[str, EvaluationRunReport] = {}
            for s in active_solver_order:
                krep = _load_verified_run_report(
                    kinase_report_path(output_dir, s, mode),
                    expected_tier=AUX_KINASE_TIER,
                    expected_eval_mode=mode,
                    expected_seed=seed,
                    expected_beta=beta,
                    expected_manifest_sha256=kinase_sha,
                    expected_harness_version=HARNESS_VERSION,
                    expected_solver_name=s,
                    expected_target_ids=kinase_ids,
                    expected_invariance_passed=verify_invariance,
                    warn_tag="distill",
                )
                if krep is not None:
                    kinase_active_reports[s] = krep
            kinase_ablation_reports: dict[str, EvaluationRunReport] = {}
            if include_ablations:
                for s in solvers_for_paradigm(pdir, include_sanity=False, include_ablations=True):
                    if not is_ablation_solver(s):
                        continue
                    krep = _load_verified_run_report(
                        kinase_report_path(output_dir, s, mode),
                        expected_tier=AUX_KINASE_TIER,
                        expected_eval_mode=mode,
                        expected_seed=seed,
                        expected_beta=beta,
                        expected_manifest_sha256=kinase_sha,
                        expected_harness_version=HARNESS_VERSION,
                        expected_solver_name=s,
                        expected_target_ids=kinase_ids,
                        expected_invariance_passed=verify_invariance,
                        warn_tag="distill",
                    )
                    if krep is not None:
                        kinase_ablation_reports[s] = krep
            if kinase_active_reports or kinase_ablation_reports:
                kinase_entries: dict[str, Any] = {
                    sname: _build_distilled_solver_entry(krep) for sname, krep in kinase_active_reports.items()
                }
                kinase_payload: dict[str, Any] = {
                    **_base_stamp(
                        manifest_sha256=kinase_sha,
                        tier=AUX_KINASE_TIER,
                        eval_mode=mode,
                        seed=seed,
                        beta=beta,
                        git_commit_sha=commit_sha,
                        timestamp_utc=stamp_utc,
                    ),
                    "taxonomy_group": pdir,
                    "n_targets": len(kinase_manifest.entries),
                    "n_solvers": len(kinase_entries),
                    "solvers": kinase_entries,
                }
                if kinase_ablation_reports:
                    kin_abl_entries: dict[str, Any] = {
                        sname: _build_distilled_solver_entry(krep) for sname, krep in kinase_ablation_reports.items()
                    }
                    kinase_payload["n_ablation_solvers"] = len(kin_abl_entries)
                    kinase_payload["ablation_solvers"] = kin_abl_entries
                kinase_path = results_dir / f"{pdir}_aux_kinase_summary.json"
                written[kinase_path.name] = _write_compact_json(kinase_path, kinase_payload)

    # Cross-paradigm champions head-to-head ledger (Schema v4.0.0: cross_paradigm_tier1_champions.json)
    champs = comp_bundle.get("cross_paradigm_champions")
    if champs is not None and not isinstance(champs, dict):
        print(
            f"[WARN:distill] Skipping malformed 'cross_paradigm_champions' "
            f"(expected dict, got {type(champs).__name__}).",
            file=sys.stderr,
        )
        champs = None
    if isinstance(champs, dict):
        raw_champions = champs.get("champions", {})
        raw_track_c = champs.get("track_c_champions")
        raw_pairs = champs.get("pairs")
        if raw_champions is not None and not isinstance(raw_champions, dict):
            print(
                f"[WARN:distill] Skipping malformed 'cross_paradigm_champions.champions' "
                f"(expected dict, got {type(raw_champions).__name__}).",
                file=sys.stderr,
            )
            raw_pairs = None
        if raw_pairs is not None and not isinstance(raw_pairs, list):
            print(
                f"[WARN:distill] Skipping malformed 'cross_paradigm_champions.pairs' "
                f"(expected list, got {type(raw_pairs).__name__}).",
                file=sys.stderr,
            )
            raw_pairs = None
        if isinstance(raw_pairs, list) and raw_pairs:
            allowed_champions_by_paradigm: dict[str, set[str]] = {
                p: _unseeded_champion_solvers(p, tracks=("A", "B", "C")) for p in CORE_PARADIGMS
            }
            allowed_track_c_by_paradigm: dict[str, set[str]] = {
                p: _unseeded_champion_solvers(p, tracks=("C",)) for p in CORE_PARADIGMS
            }
            valid_champions: dict[str, str] = {}
            if isinstance(raw_champions, dict):
                for ck, cv in raw_champions.items():
                    if not isinstance(ck, str) or ck not in CORE_PARADIGMS:
                        print(
                            f"[WARN:distill] Skipping invalid cross_paradigm_champions entry {ck!r}: unknown paradigm.",
                            file=sys.stderr,
                        )
                        continue
                    if not isinstance(cv, str) or cv not in allowed_champions_by_paradigm[ck]:
                        print(
                            f"[WARN:distill] Skipping invalid cross_paradigm_champions entry {ck!r}={cv!r}: "
                            f"must be an active unseeded Track A/B/C solver for {ck!r}.",
                            file=sys.stderr,
                        )
                        continue
                    valid_champions[ck] = cv
            valid_track_c: dict[str, str] = {}
            if isinstance(raw_track_c, dict):
                for ck, cv in raw_track_c.items():
                    if not isinstance(ck, str) or ck not in CORE_PARADIGMS:
                        continue
                    if not isinstance(cv, str) or cv not in allowed_track_c_by_paradigm[ck]:
                        print(
                            f"[WARN:distill] Skipping invalid track_c_champions entry {ck!r}={cv!r}: "
                            f"must be an active unseeded Track C solver for {ck!r}.",
                            file=sys.stderr,
                        )
                        continue
                    valid_track_c[ck] = cv
            if not valid_champions:
                print(
                    "[WARN:distill] Skipping 'cross_paradigm_champions': missing or empty validated champions map.",
                    file=sys.stderr,
                )
            valid_pairs: list[DistilledChampionPair] = []
            seen_pair_ids: set[str] = set()
            seen_paradigm_pairs: set[frozenset[str]] = set()
            req_str_keys = (
                "pair_id",
                "baseline_paradigm",
                "baseline_solver",
                "candidate_paradigm",
                "candidate_solver",
            )
            for idx, p in enumerate(raw_pairs if valid_champions else ()):
                if not isinstance(p, dict):
                    print(
                        f"[WARN:distill] Skipping malformed champion pair #{idx} "
                        f"(expected dict, got {type(p).__name__}).",
                        file=sys.stderr,
                    )
                    continue
                if not all(isinstance(p.get(k), str) and p[k] for k in req_str_keys):
                    print(
                        f"[WARN:distill] Skipping champion pair #{idx}: missing required metadata keys.",
                        file=sys.stderr,
                    )
                    continue
                pid = p["pair_id"]
                bp_paradigm = p["baseline_paradigm"]
                cp_paradigm = p["candidate_paradigm"]
                b_solver = p["baseline_solver"]
                c_solver = p["candidate_solver"]
                if bp_paradigm not in CORE_PARADIGMS or cp_paradigm not in CORE_PARADIGMS:
                    print(
                        f"[WARN:distill] Skipping champion pair '{pid}': "
                        f"unknown paradigm ({bp_paradigm!r}, {cp_paradigm!r}).",
                        file=sys.stderr,
                    )
                    continue
                if bp_paradigm == cp_paradigm:
                    print(
                        f"[WARN:distill] Skipping same-paradigm champion pair '{pid}': "
                        f"{bp_paradigm!r} vs {cp_paradigm!r}.",
                        file=sys.stderr,
                    )
                    continue
                if (
                    b_solver not in allowed_champions_by_paradigm[bp_paradigm]
                    or c_solver not in allowed_champions_by_paradigm[cp_paradigm]
                ):
                    print(
                        f"[WARN:distill] Skipping champion pair '{pid}': "
                        f"solver must be active unseeded Track A/B/C for paradigm "
                        f"({bp_paradigm}:{b_solver}, {cp_paradigm}:{c_solver}).",
                        file=sys.stderr,
                    )
                    continue
                if (
                    bp_paradigm not in valid_champions
                    or cp_paradigm not in valid_champions
                    or valid_champions[bp_paradigm] != b_solver
                    or valid_champions[cp_paradigm] != c_solver
                ):
                    print(
                        f"[WARN:distill] Skipping champion pair '{pid}': "
                        "declared solver missing from or disagrees with validated champions map.",
                        file=sys.stderr,
                    )
                    continue
                pp_key = frozenset((bp_paradigm, cp_paradigm))
                if pid in seen_pair_ids or pp_key in seen_paradigm_pairs:
                    print(
                        f"[WARN:distill] Skipping duplicate champion pair '{pid}' ({bp_paradigm} vs {cp_paradigm}).",
                        file=sys.stderr,
                    )
                    continue
                seen_pair_ids.add(pid)
                seen_paradigm_pairs.add(pp_key)
                comp_entry = _safe_compact_entry(
                    p.get("comparison"),
                    label=f"cross_paradigm_champions.{pid}",
                    expected_n_paired=expected_n_t1,
                    expected_baseline_name=b_solver,
                    expected_candidate_name=c_solver,
                )
                if comp_entry is None:
                    continue
                valid_pairs.append(
                    DistilledChampionPair(
                        pair_id=pid,
                        baseline_paradigm=bp_paradigm,
                        baseline_solver=b_solver,
                        candidate_paradigm=cp_paradigm,
                        candidate_solver=c_solver,
                        comparison=comp_entry,
                    )
                )
            if valid_champions and valid_pairs:
                n_comp_valid = sum(1 for row in valid_pairs if row.comparison.parity_comparable is True)
                min_fam_m = max(1, n_comp_valid) if n_comp_valid > 0 else 0
                raw_fam_m = champs.get("family_size_m")
                fam_m_int = _strict_int(raw_fam_m)
                if raw_fam_m is not None and (fam_m_int is None or fam_m_int < min_fam_m):
                    print(
                        f"[WARN:distill] Ignoring invalid cross_paradigm_champions.family_size_m="
                        f"{raw_fam_m!r} (must be >= {min_fam_m}); falling back to validated pair count.",
                        file=sys.stderr,
                    )
                    fam_m_int = None
                eff_fam_m = fam_m_int if fam_m_int is not None else min_fam_m

                raw_global_m = champs.get("global_holm_family_size")
                global_m_int = _strict_int(raw_global_m)
                if raw_global_m is not None and (global_m_int is None or global_m_int <= 0):
                    print(
                        f"[WARN:distill] Ignoring invalid cross_paradigm_champions.global_holm_family_size="
                        f"{raw_global_m!r}; falling back to canonical m_global={m_global}.",
                        file=sys.stderr,
                    )
                    global_m_int = None
                eff_global_m = global_m_int if global_m_int is not None else m_global

                champs_model = DistilledCrossParadigmChampions(
                    schema_version=SCHEMA_VERSION,
                    harness_version=HARNESS_VERSION,
                    protocol_version=PROTOCOL_VERSION,
                    dataset_version=DATASET_VERSION,
                    dataset_tier=LOCKED_TIER,
                    manifest_sha256=manifest_sha,
                    git_commit_sha=commit_sha,
                    timestamp_utc=stamp_utc,
                    eval_mode=mode,
                    seed=int(seed),
                    beta=float(beta),
                    n_targets=expected_n_t1,
                    champions=valid_champions,
                    track_c_champions=valid_track_c or None,
                    family_size_m=eff_fam_m,
                    global_holm_family_size=eff_global_m,
                    pairs=valid_pairs,
                )
                champs_path = results_dir / "cross_paradigm_tier1_champions.json"
                written[champs_path.name] = _write_compact_json(champs_path, champs_model.to_compact_dict())

    return written


def build_parser() -> argparse.ArgumentParser:
    """Build the unified 5-Paradigm CLI argument parser for ``scripts/run_benchmarks.py``."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            "Unified 5-Paradigm benchmark runner across classical, traditional_ml, "
            "deep_learning, hybrid, and quantum paradigms on locked v1.3 tier1_dev, "
            "aux_rigid_negatives, and aux_kinase_allostery."
        ),
    )
    parser.add_argument(
        "--paradigm",
        choices=list(PARADIGM_CHOICES),
        default="all",
        help="Target paradigm to run (default: all 5 paradigms).",
    )
    parser.add_argument(
        "--tier",
        choices=list(ALLOWED_EVAL_TIERS),
        default=None,
        help="Evaluation tier for 'full' stage: tier1_dev (default) or aux_kinase_allostery.",
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        default=None,
        help=(
            "Optional solver subset (space- and/or comma-separated; accepts registry names, "
            "ablation names, or dynamic 'path/to/solver.py:ClassName' / 'pkg.module:ClassName' specs)."
        ),
    )
    parser.add_argument(
        "--external-solver",
        nargs="+",
        default=None,
        help=(
            "External collaborator solver spec(s) ('submissions/<name>/solver.py:ClassName' "
            "or 'pkg.module:ClassName'), loaded via evalpipe.runner.load_solver without "
            "modifying src/allostery/registry.py."
        ),
    )
    parser.add_argument(
        "--include-ablations",
        action="store_true",
        default=False,
        help="Include quarantined PAVA-detrended companion solvers from ablation_registry.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target ID subset (space- and/or comma-separated).",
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
        default=None,
        help=(
            "Stages to execute: full, specificity, ablations (R1->R2 + R1->R3), r1_to_r2, "
            "r1_to_r3, kinase, compare, distill, all (space/comma-separated; default: all)."
        ),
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
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        default=False,
        help=(
            "Allow '--stages distill' on a dirty Git working tree "
            "(stamps explicit '<sha>-dirty' provenance instead of refusing)."
        ),
    )
    return parser


def resolve_stages(raw_stages: list[str] | None) -> list[str]:
    """Validate and expand CLI ``--stages`` tokens."""
    parsed = parse_token_list(raw_stages)
    if raw_stages is not None and parsed is None:
        raise ValueError(f"--stages was provided ({raw_stages!r}) but parsed to an empty stage list.")
    tokens = parsed if parsed is not None else ["all"]
    invalid = [s for s in tokens if s not in STAGE_CHOICES]
    if invalid:
        raise ValueError(f"Unknown stage(s): {invalid}. Expected subset of {STAGE_CHOICES}.")
    if "all" in tokens:
        return ["full", "specificity", "ablations", "kinase", "compare", "distill"]
    return tokens


def resolve_solvers_and_paradigms(
    paradigm: str,
    raw_solvers: list[str] | None,
    *,
    include_ablations: bool = False,
    raw_external_solvers: list[str] | None = None,
    base_dir: Path = REPO_ROOT,
) -> tuple[list[str], list[str]]:
    """Resolve explicit solver list (including external ``path:Class`` specs) and active paradigms."""
    explicit_solvers = parse_token_list(raw_solvers)
    if raw_solvers is not None and explicit_solvers is None:
        raise ValueError(f"--solvers was provided ({raw_solvers!r}) but parsed to an empty solver list.")
    external_specs = parse_token_list(raw_external_solvers)
    if raw_external_solvers is not None and external_specs is None:
        raise ValueError(f"--external-solver was provided ({raw_external_solvers!r}) but parsed to an empty spec list.")
    if explicit_solvers is not None or external_specs is not None:
        all_known = set(list_solvers(include_sanity=True, include_ablations=True))
        resolved_names: list[str] = []
        paradigms: list[str] = []
        unknown: list[str] = []
        for tok in explicit_solvers or ():
            if is_external_solver_spec(tok):
                binding = resolve_external_solver_spec(tok, base_dir=base_dir)
                if binding.solver_name not in resolved_names:
                    resolved_names.append(binding.solver_name)
                if binding.paradigm_dir not in paradigms:
                    paradigms.append(binding.paradigm_dir)
            elif tok in all_known:
                if tok not in resolved_names:
                    resolved_names.append(tok)
                pdir = solver_paradigm_dir(tok)
                if pdir not in paradigms:
                    paradigms.append(pdir)
            else:
                unknown.append(tok)
        if unknown:
            raise ValueError(f"Unknown solver(s): {unknown}")
        for spec in external_specs or ():
            if not is_external_solver_spec(spec):
                raise ValueError(
                    f"Invalid --external-solver spec {spec!r}: expected "
                    "'path/to/solver.py:ClassName' or 'pkg.module:ClassName'."
                )
            binding = resolve_external_solver_spec(spec, base_dir=base_dir)
            if binding.solver_name not in resolved_names:
                resolved_names.append(binding.solver_name)
            if binding.paradigm_dir not in paradigms:
                paradigms.append(binding.paradigm_dir)
        return resolved_names, paradigms

    if paradigm == "all":
        paradigms = list(CORE_PARADIGMS)
        return (
            list(solvers_for_paradigm("all", include_sanity=True, include_ablations=include_ablations)),
            paradigms,
        )

    solvers = list(
        solvers_for_paradigm(
            paradigm,
            include_sanity=(paradigm == "classical"),
            include_ablations=include_ablations,
        )
    )
    return solvers, [paradigm_dir_name(paradigm)]


def validate_cli_numeric_args(
    *,
    seed: int = DEFAULT_SEED,
    beta: float,
    timeout_sec: float,
    stall_timeout_sec: float,
    n_spatial_permutations: int,
) -> None:
    """Validate CLI numeric flags upfront (reject non-finite or out-of-range parameters)."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"--seed must be an integer >= 0 (got {seed!r}).")
    if isinstance(beta, bool) or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"--beta must be finite and > 0 (got {beta!r}).")
    if isinstance(timeout_sec, bool) or not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        raise ValueError(f"--timeout-sec must be finite and > 0 (got {timeout_sec!r}).")
    if isinstance(stall_timeout_sec, bool) or not math.isfinite(stall_timeout_sec) or stall_timeout_sec <= 0.0:
        raise ValueError(f"--stall-timeout-sec must be finite and > 0 (got {stall_timeout_sec!r}).")
    if (
        isinstance(n_spatial_permutations, bool)
        or not isinstance(n_spatial_permutations, int)
        or n_spatial_permutations < 2
    ):
        raise ValueError(f"--n-spatial-permutations must be an integer >= 2 (got {n_spatial_permutations!r}).")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    clear_external_solver_cache()
    try:
        return _main_impl(argv)
    finally:
        clear_external_solver_cache()


def _main_impl(argv: list[str] | None = None) -> int:
    """Inner CLI entrypoint executed with isolated external solver cache."""
    argv_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv_list)
    explicit_tier_flag = args.tier is not None

    try:
        validate_cli_numeric_args(
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
            stall_timeout_sec=args.stall_timeout_sec,
            n_spatial_permutations=args.n_spatial_permutations,
        )
        stages = resolve_stages(args.stages)
        raw_stage_tokens = parse_token_list(args.stages) or ["all"]
        solver_names, paradigms = resolve_solvers_and_paradigms(
            args.paradigm,
            args.solvers,
            include_ablations=args.include_ablations,
            raw_external_solvers=args.external_solver,
        )
        args.classical_leader = validate_classical_leader(args.classical_leader)
    except (ValueError, FileNotFoundError, ImportError, AttributeError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    target_ids = parse_token_list(args.targets)
    if args.targets is not None and target_ids is None:
        print(
            f"Error: --targets was provided ({args.targets!r}) but parsed to an empty target list.",
            file=sys.stderr,
        )
        return 2
    neg_target_ids = parse_token_list(args.neg_targets)
    if args.neg_targets is not None and neg_target_ids is None:
        print(
            f"Error: --neg-targets was provided ({args.neg_targets!r}) but parsed to an empty target list.",
            file=sys.stderr,
        )
        return 2
    is_subset = target_ids is not None or neg_target_ids is not None
    explicit_distill = "distill" in raw_stage_tokens
    if is_subset and explicit_distill:
        print(
            "Error: Stage 'distill' cannot be run explicitly with --targets or --neg-targets "
            "(refusing to overwrite full-cohort results_dir from a subset invocation).",
            file=sys.stderr,
        )
        return 2
    output_dir = args.output_dir.resolve()
    results_dir = args.results_dir.resolve()
    eval_tier: AllowedEvalTier = args.tier or LOCKED_TIER

    tier1_eval_stages = {"full", "specificity", "ablations", "r1_to_r2", "r1_to_r3", "compare"}
    tier1_only_stages = {"specificity", "ablations", "r1_to_r2", "r1_to_r3", "compare"}
    kinase_only_eval = not any(s in stages for s in tier1_eval_stages)

    # Strict cross-tier --targets isolation so subset runs NEVER drop target_ids to None
    # and overwrite canonical full-cohort outputs on the opposite tier.
    skip_kinase_cross_tier = False
    skip_tier1_cross_tier = False
    if target_ids is not None:
        if eval_tier == LOCKED_TIER:
            if explicit_tier_flag or not kinase_only_eval:
                if "kinase" in raw_stage_tokens:
                    print(
                        "Error: Stage 'kinase' cannot be requested explicitly with --targets under "
                        "--tier tier1_dev (use --tier aux_kinase_allostery --stages kinase --targets ... "
                        "for kinase subsets).",
                        file=sys.stderr,
                    )
                    return 2
                if "kinase" in stages:
                    skip_kinase_cross_tier = True
        elif eval_tier == AUX_KINASE_TIER:
            explicit_t1 = [s for s in raw_stage_tokens if s in tier1_only_stages]
            if explicit_t1:
                print(
                    f"Error: tier1_dev-only stage(s) {explicit_t1} cannot be requested explicitly with "
                    "--targets under --tier aux_kinase_allostery (use --tier tier1_dev for tier1_dev subsets).",
                    file=sys.stderr,
                )
                return 2
            if any(s in stages for s in tier1_only_stages):
                skip_tier1_cross_tier = True

    if not solver_names and any(
        s in stages for s in ("full", "specificity", "ablations", "r1_to_r2", "r1_to_r3", "kinase")
    ):
        print(f"No registered solvers found for paradigm={args.paradigm!r}; nothing to run.")
        return 0

    explicit_external_names = [s for s in solver_names if s in _EXTERNAL_SOLVERS]

    if "full" in stages:
        run_full_evaluations(
            solver_names,
            output_dir=output_dir,
            tier=eval_tier,
            target_ids=target_ids,
            mode=args.mode,
            seed=args.seed,
            beta=args.beta,
            timeout_sec=args.timeout_sec,
            stall_timeout_sec=args.stall_timeout_sec,
            verify_invariance=args.verify_invariance,
            skip_existing=args.skip_existing,
        )

    if "kinase" in stages and not ("full" in stages and eval_tier == AUX_KINASE_TIER):
        if skip_kinase_cross_tier:
            print(
                "[WARN:kinase] Skipping 'kinase' stage because --targets targets tier1_dev "
                "(refusing to overwrite canonical full-cohort kinase/ outputs).",
                file=sys.stderr,
            )
        else:
            run_kinase_evaluations(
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
        if skip_tier1_cross_tier:
            print(
                "[WARN:specificity] Skipping 'specificity' stage because --targets targets "
                "aux_kinase_allostery (refusing to run full-cohort tier1_dev specificity).",
                file=sys.stderr,
            )
        else:
            spec_solvers = solver_names
            if args.solvers is None and args.external_solver is None and not args.include_ablations:
                spec_solvers = [s for s in spec_solvers if not is_ablation_solver(s)]
            run_specificity_stage(
                spec_solvers,
                output_dir=output_dir,
                target_ids=target_ids if eval_tier == LOCKED_TIER else None,
                neg_target_ids=neg_target_ids,
                seed=args.seed,
                beta=args.beta,
                timeout_sec=args.timeout_sec,
                stall_timeout_sec=args.stall_timeout_sec,
                n_spatial_permutations=args.n_spatial_permutations,
                skip_existing=args.skip_existing,
            )

    run_r2 = "ablations" in stages or "r1_to_r2" in stages
    run_r3 = "ablations" in stages or "r1_to_r3" in stages
    if run_r2 or run_r3:
        if skip_tier1_cross_tier:
            skipped_abls = [n for n, flag in (("r1_to_r2", run_r2), ("r1_to_r3", run_r3)) if flag]
            print(
                f"[WARN:ablations] Skipping {', '.join(skipped_abls)} stage(s) because --targets targets "
                "aux_kinase_allostery (refusing to run full-cohort tier1_dev ablations).",
                file=sys.stderr,
            )
        else:
            abl_solvers = solver_names
            if args.solvers is None and args.external_solver is None and not args.include_ablations:
                abl_solvers = [s for s in abl_solvers if not is_ablation_solver(s)]
            if run_r2:
                run_r1_to_r2_ablations(
                    abl_solvers,
                    output_dir=output_dir,
                    target_ids=target_ids if eval_tier == LOCKED_TIER else None,
                    mode=args.mode,
                    seed=args.seed,
                    beta=args.beta,
                    timeout_sec=args.timeout_sec,
                    stall_timeout_sec=args.stall_timeout_sec,
                    verify_invariance=args.verify_invariance,
                )
            if run_r3:
                run_r1_to_r3_ablations(
                    abl_solvers,
                    output_dir=output_dir,
                    target_ids=target_ids if eval_tier == LOCKED_TIER else None,
                    mode=args.mode,
                    seed=args.seed,
                    beta=args.beta,
                    timeout_sec=args.timeout_sec,
                    stall_timeout_sec=args.stall_timeout_sec,
                    verify_invariance=args.verify_invariance,
                )

    if "compare" in stages:
        if skip_tier1_cross_tier:
            print(
                "[WARN:compare] Skipping 'compare' stage because --targets targets "
                "aux_kinase_allostery (refusing to run full-cohort tier1_dev comparisons).",
                file=sys.stderr,
            )
        else:
            run_comparisons_stage(
                paradigms,
                output_dir=output_dir,
                results_dir=results_dir,
                classical_leader=args.classical_leader,
                target_ids=target_ids if eval_tier == LOCKED_TIER else None,
                include_ablations=args.include_ablations,
                mode=args.mode,
                seed=args.seed,
                beta=args.beta,
                verify_invariance=args.verify_invariance,
                extra_solvers=explicit_external_names,
            )

    if "distill" in stages:
        if is_subset:
            print(
                "[WARN:distill] Skipping 'distill' stage because --targets/--neg-targets subset is active "
                "(full-cohort results_dir left untouched).",
                file=sys.stderr,
            )
        else:
            try:
                written = distill_compact_results(
                    paradigms,
                    output_dir=output_dir,
                    results_dir=results_dir,
                    include_ablations=args.include_ablations,
                    mode=args.mode,
                    seed=args.seed,
                    beta=args.beta,
                    n_spatial_permutations=args.n_spatial_permutations,
                    verify_invariance=args.verify_invariance,
                    allow_dirty=args.allow_dirty,
                    extra_solvers=explicit_external_names,
                )
            except RuntimeError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 2
            for fname, nbytes in sorted(written.items()):
                print(f"[DISTILL] {fname:46s} {nbytes:7,d} B / {MAX_EXPERIMENT_JSON_BYTES:,d} B")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
