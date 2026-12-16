"""Cross-environment ground-truth-free input export and offline prediction evaluation.

Enables external GPU, Colab, cloud QPU (AWS Braket / Qiskit / PennyLane), and
non-Python (Julia / C++ / Rust) solvers to run with 100% parity against the locked
``evalpipe`` pipeline, exporting complete structural/chemical/energetic inputs
(sequence, ``residue_comps``, ``cb_coords``, ``ca_neighbors_10a``, ``heavy_atoms``,
and ``eps_matrix``) while strictly omitting all ground-truth allosteric labels.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from evalpipe import HARNESS_VERSION
from evalpipe.contract import (
    FAILED_STATUSES,
    BenchmarkTier,
    EvaluationRunReport,
    SolverMetadata,
    SolverOutput,
    TargetEvalRecord,
)
from evalpipe.hygiene import (
    AA3_TO_1,
    build_structural_graph,
    load_and_clean_structure,
    load_and_clean_structure_with_atoms,
)
from evalpipe.manifests import compute_sha256
from evalpipe.runner import (
    _default_repo_root,
    _enforce_holdout_guard,
    _entry_seq_bounds,
    _evaluate_single_target,
    _git_provenance,
    _load_and_verify_tier_manifest,
    _summarize_records,
)


def export_tier_inputs(
    tier: BenchmarkTier = "tier1_dev",
    output_dir: str | Path = Path("outputs/exported_inputs"),
    beta: float = 0.5,
    *,
    include_orthosteric_keys: bool = True,
    include_heavy_atoms: bool = True,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
) -> Path:
    """Export ground-truth-FREE JSON input bundles for cross-environment/non-Python solvers (Protocol v3.4).

    Exports complete structural, sequence, chemical, and energetic inputs:
    ``residue_keys``, ``residue_comps``, ``sequence``, ``ca_coords``, ``cb_coords``,
    ``rsasa``, ``ca_neighbors_10a``, ``z_b``, optional ``heavy_atoms``, ``orthosteric_keys``,
    ``graph_edges`` (``[i, j, weight, is_backbone, eps]``), and sparse upper-triangle
    ``eps_matrix``. ZERO ``allosteric_residues`` or holo ground truth are exported.
    When ``include_orthosteric_keys=False`` (CLI ``--unseeded``), ``orthosteric_keys``
    are stripped to ``[]`` to enforce blind parity with native ``evaluate_solver``.
    """
    _enforce_holdout_guard(
        tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )
    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    manifest, manifest_sha, _ = _load_and_verify_tier_manifest(root, tier)

    out_base = Path(output_dir)
    if not out_base.is_absolute():
        out_base = root / out_base
    tier_dir = out_base / tier
    tier_dir.mkdir(parents=True, exist_ok=True)
    seed_regime = "seeded" if include_orthosteric_keys else "unseeded"

    index_targets: list[dict[str, Any]] = []
    for entry in manifest.entries:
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
        n = len(structure.residues)

        w_upper = np.triu(graph.weight_matrix, k=1)
        ei, ej = np.where(w_upper > 0.0)
        graph_edges = [
            [
                int(i),
                int(j),
                float(w_upper[i, j]),
                bool(graph.backbone_mask[i, j]),
                float(graph.eps_matrix[i, j]),
            ]
            for i, j in zip(ei, ej, strict=True)
        ]

        eps_upper = np.triu(graph.eps_matrix, k=1)
        eps_i, eps_j = np.where(eps_upper != 0.0)
        eps_entries = [
            [int(i), int(j), float(eps_upper[i, j])]
            for i, j in zip(eps_i, eps_j, strict=True)
        ]

        residue_comps = [r.comp for r in structure.residues]
        sequence = "".join(AA3_TO_1.get(comp, "X") for comp in residue_comps)

        payload: dict[str, Any] = {
            "harness_version": HARNESS_VERSION,
            "tier": tier,
            "manifest_sha256": manifest_sha,
            "beta": float(beta),
            "include_orthosteric_keys": bool(include_orthosteric_keys),
            "seed_regime": seed_regime,
            "target_id": entry.target_id,
            "stratum": entry.stratum,
            "archetype": entry.archetype,
            "apo_pdb": entry.apo_pdb,
            "resolution_tier": structure.resolution_tier.value,
            "b_factor_valid": structure.b_factor_valid,
            "n_residues": n,
            "residue_keys": [r.key for r in structure.residues],
            "residue_comps": residue_comps,
            "sequence": sequence,
            "ca_coords": structure.ca_coords.tolist(),
            "cb_coords": structure.cb_coords.tolist(),
            "rsasa": structure.rsasa_array.tolist(),
            "ca_neighbors_10a": [int(v) for v in structure.ca_neighbors_10a_array.tolist()],
            "z_b": structure.z_b_array.tolist(),
            "orthosteric_keys": list(entry.orthosteric_residues) if include_orthosteric_keys else [],
            "graph_edges": graph_edges,
            "eps_matrix": {
                "format": "coo_upper",
                "shape": [n, n],
                "entries": eps_entries,
            },
        }
        if include_heavy_atoms:
            payload["heavy_atoms"] = [
                [
                    [atom_name, elem, [float(xyz[0]), float(xyz[1]), float(xyz[2])]]
                    for atom_name, elem, xyz in atoms_i
                ]
                for atoms_i in structure.heavy_atoms_by_idx
            ]

        target_file = tier_dir / f"{entry.target_id}.json"
        target_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        index_targets.append(
            {
                "target_id": entry.target_id,
                "file": target_file.name,
                "n_residues": n,
                "resolution_tier": structure.resolution_tier.value,
            }
        )

    index_payload = {
        "harness_version": HARNESS_VERSION,
        "tier": tier,
        "manifest_sha256": manifest_sha,
        "beta": float(beta),
        "include_orthosteric_keys": bool(include_orthosteric_keys),
        "include_heavy_atoms": bool(include_heavy_atoms),
        "seed_regime": seed_regime,
        "n_targets": len(index_targets),
        "targets": index_targets,
    }
    (tier_dir / "index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return tier_dir


def _validate_external_predictions_provenance(
    raw_doc: dict[str, Any],
    metadata: SolverMetadata,
    *,
    require_invariance: bool = False,
) -> dict[str, Any] | None:
    """Validate seed-regime consistency and optional SE(3) invariance metadata on external predictions."""
    raw_regime = raw_doc.get("seed_regime")
    if raw_regime is not None:
        regime_str = str(raw_regime).strip().lower()
        if regime_str not in ("seeded", "unseeded"):
            raise ValueError(
                f"Invalid seed_regime '{raw_regime}' in predictions JSON (expected 'seeded' or 'unseeded')."
            )
        if regime_str == "seeded" and not metadata.uses_orthosteric_seed:
            raise ValueError(
                "Seed-regime inconsistency: solver declares uses_orthosteric_seed=False "
                "but predictions file declares seed_regime='seeded'."
            )
        if regime_str == "unseeded" and metadata.uses_orthosteric_seed:
            raise ValueError(
                "Seed-regime inconsistency: solver declares uses_orthosteric_seed=True "
                "but predictions file declares seed_regime='unseeded'."
            )

    for bool_key in ("used_orthosteric_keys", "include_orthosteric_keys"):
        if bool_key in raw_doc and raw_doc[bool_key] is not None:
            flag = bool(raw_doc[bool_key])
            if flag != bool(metadata.uses_orthosteric_seed):
                raise ValueError(
                    f"Seed-regime inconsistency: solver declares uses_orthosteric_seed={metadata.uses_orthosteric_seed} "
                    f"but predictions file declares {bool_key}={flag}."
                )

    raw_inv = raw_doc.get("invariance_check")
    if raw_inv is None:
        if require_invariance:
            raise ValueError(
                "Predictions JSON is missing required 'invariance_check' metadata (require_invariance=True)."
            )
        return None

    if not isinstance(raw_inv, dict):
        raise ValueError("'invariance_check' in predictions JSON must be a JSON object.")
    if "passed" not in raw_inv or not isinstance(raw_inv["passed"], bool):
        raise ValueError("'invariance_check' in predictions JSON must include boolean 'passed'.")
    passed = bool(raw_inv["passed"])
    drift = raw_inv.get("max_abs_score_drift")
    if passed:
        if drift is None or not isinstance(drift, (int, float)) or not math.isfinite(float(drift)):
            raise ValueError(
                "'invariance_check' declares passed=True but lacks a finite 'max_abs_score_drift'."
            )
        if float(drift) > 1e-6:
            raise ValueError(
                f"'invariance_check' declares passed=True but max_abs_score_drift={float(drift):.3e} > 1e-6."
            )
    elif require_invariance:
        raise ValueError(
            "'invariance_check' in predictions JSON has passed=False (require_invariance=True)."
        )
    return dict(raw_inv)


def evaluate_predictions_file(
    predictions_path: str | Path,
    *,
    tier: BenchmarkTier = "tier1_dev",
    mode: Literal["fast", "full"] = "fast",
    beta: float = 0.5,
    seed: int = 42,
    require_invariance: bool = False,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> EvaluationRunReport:
    """Evaluate a standardized predictions JSON file with exact parity to ``evaluate_solver`` (Protocol v3.4)."""
    if mode not in ("fast", "full"):
        raise ValueError(f"Invalid mode '{mode}'. Expected 'fast' or 'full'.")

    _enforce_holdout_guard(
        tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )

    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    pred_path = Path(predictions_path)
    if not pred_path.is_absolute():
        if not pred_path.exists():
            pred_path = root / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    raw_doc = json.loads(pred_path.read_text(encoding="utf-8"))
    if not isinstance(raw_doc, dict) or "metadata" not in raw_doc or "predictions" not in raw_doc:
        raise ValueError(
            "Predictions JSON must be an object containing 'metadata' and 'predictions' keys."
        )

    metadata = SolverMetadata.model_validate(raw_doc["metadata"])
    validated_invariance = _validate_external_predictions_provenance(
        raw_doc, metadata, require_invariance=require_invariance
    )
    pred_list = raw_doc["predictions"]
    if not isinstance(pred_list, list):
        raise ValueError("'predictions' must be a JSON list of per-target prediction objects.")

    preds_by_target: dict[str, dict[str, Any]] = {}
    for item in pred_list:
        if isinstance(item, dict) and "target_id" in item:
            preds_by_target[str(item["target_id"])] = item

    manifest, manifest_sha, manifest_hashes = _load_and_verify_tier_manifest(root, tier)
    git_sha, git_dirty = _git_provenance(root)

    records: list[TargetEvalRecord] = []
    for entry in manifest.entries:
        cif_path = root / entry.apo_cif_path
        min_seq, max_seq = _entry_seq_bounds(entry)
        structure, raw_atoms = load_and_clean_structure_with_atoms(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        graph = build_structural_graph(structure, beta=beta)

        item = preds_by_target.get(entry.target_id)
        solver_out: SolverOutput | None = None
        err_msg: str | None = None
        item_rt: float | None = None
        if item is None:
            err_msg = f"Missing prediction for target_id '{entry.target_id}' (fixed full denominator)."
        else:
            item_rt = float(item.get("runtime_sec", 0.0))
            try:
                solver_out = SolverOutput(
                    target_id=str(item["target_id"]),
                    residue_keys=item["residue_keys"],
                    residue_scores=item["residue_scores"],
                    connectivity_matrix=item.get("connectivity_matrix"),
                    metadata=metadata,
                    runtime_sec=item_rt,
                )
            except Exception as exc:
                err_msg = f"Invalid prediction payload for '{entry.target_id}': {exc}"

        rec = _evaluate_single_target(
            entry,
            structure,
            graph,
            solver_out,
            error_message=err_msg,
            failure_status="failed_crash",
            elapsed_runtime_sec=item_rt,
            mode=mode,
            seed=seed,
            base_dir=root,
            solver=None,
            raw_atoms=raw_atoms,
        )
        records.append(rec)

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
        manifest_sha256=manifest_sha,
        manifest_hashes=manifest_hashes,
        solver_spec=str(pred_path),
        solver_sha256=compute_sha256(pred_path),
        solver_metadata=metadata,
        n_targets_total=len(records),
        n_evaluated=sum(1 for r in records if r.status == "ok"),
        n_blind=sum(1 for r in records if r.status == "blind_predicted"),
        n_failed=sum(1 for r in records if r.status in FAILED_STATUSES),
        invariance_check=validated_invariance,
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
