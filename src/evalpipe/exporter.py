"""Cross-environment ground-truth-free input export and offline prediction evaluation.

Enables external GPU, Colab, cloud QPU (AWS Braket / Qiskit / PennyLane), and
non-Python (Julia / C++ / Rust) solvers to run with 100% parity against the locked
``evalpipe`` pipeline, exporting complete structural/chemical/energetic/SIFTS inputs
(sequence, ``residue_comps``, ``cb_coords``, ``ca_neighbors_10a``, ``uniprot_ids``,
``canonical_seq_ids``, ``method``, ``resolution_A``, ``chains``, gated ``ca_b``,
optional ``heavy_atoms``, ``graph_edges``, ``heavy_atom_edge_count``,
``edge_class_counts``, and ``eps_matrix``) while strictly omitting all ground-truth
allosteric labels, ``stratum``, and ``archetype``.

Invariance verification on offline predictions is performed independently by the
harness using deterministic SE(3)+permutation probes (``with_invariance_probes=True``
and ``invariance_predictions``), never by trusting self-attested honor-system fields.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from evalpipe._validation import (
    is_constant_array,
)
from evalpipe._validation import (
    loads_json_no_duplicate_keys as _loads_json_no_duplicate_keys,
)
from evalpipe._version import HARNESS_VERSION
from evalpipe.contract import (
    FAILED_STATUSES,
    STOCHASTIC_QUANTUM_MODES,
    BenchmarkTier,
    EvaluationRunReport,
    PreMeasurementArtifact,
    SolverMetadata,
    SolverOutput,
    TargetEvalRecord,
    _extract_shots_from_provenance,
    validate_external_predictions_provenance,
)
from evalpipe.hygiene import (
    AA3_TO_1,
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
    load_and_clean_structure_with_atoms,
)
from evalpipe.invariance import (
    align_block_assignments,
    align_solver_output,
    make_se3_permuted_bundle,
    verify_premeasurement_artifact_invariance,
    verify_stage2_hardware_invariance,
)
from evalpipe.manifests import compute_sha256, entry_seq_bounds
from evalpipe.models import BenchmarkEntry
from evalpipe.runner import (
    _default_repo_root,
    _enforce_holdout_guard,
    _evaluate_single_target,
    _git_provenance,
    _load_and_verify_tier_manifest,
    _summarize_records,
)
from evalpipe.specificity import canonical_pseudo_orthosteric_patch


def _select_invariance_probe_indices(
    entries: list[BenchmarkEntry],
    chains_by_idx: list[list[str]],
) -> list[int]:
    """Select the canonical monomer, oligomer, and biological assembly probe target indices."""
    selected: list[int] = []
    checked_monomer = False
    checked_oligomer = False
    checked_assembly = False
    for idx, (entry, chains) in enumerate(zip(entries, chains_by_idx, strict=True)):
        if entry.stratum in ("blind", "rigid_negative"):
            continue
        is_assembly = ("_asm" in entry.apo_cif_path.lower()) or any("-" in c for c in chains)
        is_oligo = len(chains) > 1
        should_check = (
            (not is_oligo and not checked_monomer)
            or (is_oligo and not is_assembly and not checked_oligomer)
            or (is_assembly and not checked_assembly)
        )
        if should_check:
            selected.append(idx)
            if is_assembly:
                checked_assembly = True
                if not is_oligo:
                    checked_monomer = True
            elif is_oligo:
                checked_oligomer = True
            else:
                checked_monomer = True
    return selected


def _serialize_structure_payload(
    *,
    target_id: str,
    apo_pdb: str,
    structure: CleanedStructure,
    graph: GraphBundle,
    tier: str,
    manifest_sha: str,
    beta: float,
    include_orthosteric_keys: bool,
    orthosteric_keys: list[str],
    include_heavy_atoms: bool,
    seed_regime: str,
) -> dict[str, Any]:
    """Serialize a ground-truth-free, stratum/archetype-free input bundle for one structure."""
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
    eps_entries = [[int(i), int(j), float(eps_upper[i, j])] for i, j in zip(eps_i, eps_j, strict=True)]

    residue_comps = [r.comp for r in structure.residues]
    sequence = "".join(AA3_TO_1.get(comp, "X") for comp in residue_comps)
    ca_b_list = (
        [float(r.ca_b) if r.ca_b is not None else None for r in structure.residues]
        if structure.b_factor_valid
        else [None] * n
    )

    payload: dict[str, Any] = {
        "harness_version": HARNESS_VERSION,
        "tier": tier,
        "manifest_sha256": manifest_sha,
        "beta": float(beta),
        "include_orthosteric_keys": bool(include_orthosteric_keys),
        "seed_regime": seed_regime,
        "target_id": target_id,
        "apo_pdb": apo_pdb,
        "method": structure.method,
        "resolution_A": structure.resolution_A,
        "chains": list(structure.chains),
        "resolution_tier": structure.resolution_tier.value,
        "b_factor_valid": structure.b_factor_valid,
        "n_residues": n,
        "residue_keys": [r.key for r in structure.residues],
        "residue_comps": residue_comps,
        "sequence": sequence,
        "uniprot_ids": [r.uniprot_id for r in structure.residues],
        "canonical_seq_ids": [r.canonical_seq_id for r in structure.residues],
        "ca_coords": structure.ca_coords.tolist(),
        "cb_coords": structure.cb_coords.tolist(),
        "rsasa": structure.rsasa_array.tolist(),
        "ca_neighbors_10a": [int(v) for v in structure.ca_neighbors_10a_array.tolist()],
        "ca_b": ca_b_list,
        "z_b": structure.z_b_array.tolist(),
        "orthosteric_keys": list(orthosteric_keys) if include_orthosteric_keys else [],
        "heavy_atom_edge_count": int(graph.heavy_atom_edge_count),
        "edge_class_counts": dict(graph.edge_class_counts),
        "graph_edges": graph_edges,
        "eps_matrix": {
            "format": "coo_upper",
            "shape": [n, n],
            "entries": eps_entries,
        },
    }
    if include_heavy_atoms:
        payload["heavy_atoms"] = [
            [[atom_name, elem, [float(xyz[0]), float(xyz[1]), float(xyz[2])]] for atom_name, elem, xyz in atoms_i]
            for atoms_i in structure.heavy_atoms_by_idx
        ]
    return payload


def export_tier_inputs(
    tier: BenchmarkTier = "tier1_dev",
    output_dir: str | Path = Path("outputs/exported_inputs"),
    beta: float = 0.5,
    *,
    include_orthosteric_keys: bool = True,
    include_heavy_atoms: bool = True,
    with_invariance_probes: bool = False,
    seed: int = 42,
    n_invariance_rotations: int = 2,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
) -> Path:
    """Export ground-truth-FREE JSON input bundles for cross-environment/non-Python solvers (Protocol v3.5).

    Exports complete structural, sequence, SIFTS, chemical, and energetic inputs while
    strictly omitting ``allosteric_residues``, ``stratum``, ``archetype``, and holo labels.
    When ``with_invariance_probes=True``, also exports deterministic SE(3)+permuted
    probe bundles under ``<tier>/invariance_probes/`` without exposing permutation maps so
    ``evaluate_predictions_file(..., require_invariance=True)`` can independently verify
    score and ``connectivity_matrix`` invariance.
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
    loaded_pairs: list[tuple[BenchmarkEntry, CleanedStructure, GraphBundle]] = []
    for entry in manifest.entries:
        cif_path = root / entry.apo_cif_path
        min_seq, max_seq = entry_seq_bounds(entry)
        structure = load_and_clean_structure(
            cif_path,
            chains=entry.apo_chains,
            min_seq=min_seq,
            max_seq=max_seq,
            fallback_resolution_A=entry.apo_resolution_A,
        )
        graph = build_structural_graph(structure, beta=beta)
        loaded_pairs.append((entry, structure, graph))

        export_ortho = list(entry.orthosteric_residues)
        pseudo_ortho: list[str] | None = None
        if entry.stratum == "rigid_negative":
            pseudo_ortho = canonical_pseudo_orthosteric_patch(structure)
            if include_orthosteric_keys and not export_ortho:
                export_ortho = list(pseudo_ortho)

        payload = _serialize_structure_payload(
            target_id=entry.target_id,
            apo_pdb=entry.apo_pdb,
            structure=structure,
            graph=graph,
            tier=tier,
            manifest_sha=manifest_sha,
            beta=beta,
            include_orthosteric_keys=include_orthosteric_keys,
            orthosteric_keys=export_ortho,
            include_heavy_atoms=include_heavy_atoms,
            seed_regime=seed_regime,
        )
        if pseudo_ortho is not None:
            payload["pseudo_orthosteric_keys"] = list(pseudo_ortho)
        target_file = tier_dir / f"{entry.target_id}.json"
        target_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        index_targets.append(
            {
                "target_id": entry.target_id,
                "file": target_file.name,
                "n_residues": len(structure.residues),
                "resolution_tier": structure.resolution_tier.value,
            }
        )

    probe_index: list[dict[str, Any]] = []
    if with_invariance_probes:
        probe_dir = tier_dir / "invariance_probes"
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_indices = _select_invariance_probe_indices(
            [e for e, _, _ in loaded_pairs],
            [list(s.chains) for _, s, _ in loaded_pairs],
        )
        n_rot = max(1, int(n_invariance_rotations))
        for p_idx in probe_indices:
            entry, structure, graph = loaded_pairs[p_idx]
            for rot_idx in range(n_rot):
                xf_struct, xf_graph, _, _ = make_se3_permuted_bundle(structure, graph, seed=seed, rot_idx=rot_idx)
                probe_id = f"{entry.target_id}__rot{rot_idx}"
                probe_payload = _serialize_structure_payload(
                    target_id=entry.target_id,
                    apo_pdb=entry.apo_pdb,
                    structure=xf_struct,
                    graph=xf_graph,
                    tier=tier,
                    manifest_sha=manifest_sha,
                    beta=beta,
                    include_orthosteric_keys=include_orthosteric_keys,
                    orthosteric_keys=list(entry.orthosteric_residues),
                    include_heavy_atoms=include_heavy_atoms,
                    seed_regime=seed_regime,
                )
                probe_payload["probe_id"] = probe_id
                probe_payload["rot_idx"] = rot_idx
                probe_payload["probe_seed"] = int(seed)
                probe_file = probe_dir / f"{probe_id}.json"
                probe_file.write_text(json.dumps(probe_payload, indent=2) + "\n", encoding="utf-8")
                probe_index.append(
                    {
                        "probe_id": probe_id,
                        "target_id": entry.target_id,
                        "rot_idx": rot_idx,
                        "file": f"invariance_probes/{probe_file.name}",
                    }
                )

    index_payload: dict[str, Any] = {
        "harness_version": HARNESS_VERSION,
        "tier": tier,
        "manifest_sha256": manifest_sha,
        "beta": float(beta),
        "include_orthosteric_keys": bool(include_orthosteric_keys),
        "include_heavy_atoms": bool(include_heavy_atoms),
        "with_invariance_probes": bool(with_invariance_probes),
        "seed": int(seed),
        "seed_regime": seed_regime,
        "n_targets": len(index_targets),
        "targets": index_targets,
    }
    if with_invariance_probes:
        index_payload["invariance_probes"] = probe_index
    (tier_dir / "index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return tier_dir


def _parse_strict_nonneg_int(
    raw: Any,
    *,
    field_name: str,
    allow_digit_str: bool = False,
) -> int:
    """Strictly parse a non-negative integer index, rejecting bools, floats, negatives, and non-digit strings."""
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be a non-negative integer, not bool (got {raw!r}).")
    if isinstance(raw, (int, np.integer)):
        iv = int(raw)
        if iv < 0:
            raise ValueError(f"{field_name} must be >= 0 (got {iv}).")
        return iv
    if allow_digit_str and isinstance(raw, str):
        if raw.isascii() and raw.isdigit():
            return int(raw)
        raise ValueError(f"{field_name} must be a non-negative ASCII integer string (got {raw!r}).")
    raise ValueError(f"{field_name} must be a strict non-negative integer, got {raw!r} ({type(raw).__name__}).")


def _parse_optional_str_field(
    item: dict[str, Any],
    key: str,
    *,
    context: str,
) -> str:
    """Parse an optional string field, mapping ``None`` to ``""`` and rejecting non-string types."""
    raw = item.get(key)
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"{context} '{key}' must be a string or null, got {type(raw).__name__} ({raw!r}).")
    return raw.strip()


def _verify_offline_invariance_predictions(
    raw_doc: dict[str, Any],
    metadata: SolverMetadata,
    *,
    entries: list[BenchmarkEntry],
    structures_by_id: dict[str, CleanedStructure],
    graphs_by_id: dict[str, GraphBundle],
    main_outputs_by_id: dict[str, SolverOutput],
    invalid_main_errors_by_id: dict[str, str] | None = None,
    record_status_by_id: dict[str, str] | None = None,
    seed: int,
    n_rotations: int = 2,
) -> dict[str, Any]:
    """Independently verify offline SE(3)+permutation probe predictions against main predictions."""
    raw_probes = raw_doc.get("invariance_predictions")
    if not isinstance(raw_probes, (list, dict)):
        raise ValueError("'invariance_predictions' must be a JSON list or dict keyed by probe_id.")

    probe_map: dict[tuple[str, int], dict[str, Any]] = {}
    if isinstance(raw_probes, list):
        for idx_item, item in enumerate(raw_probes):
            if not isinstance(item, dict):
                raise ValueError(f"invariance_predictions[{idx_item}] must be a JSON object.")
            ctx = f"invariance_predictions[{idx_item}]"
            tid = _parse_optional_str_field(item, "target_id", context=ctx)
            pid = _parse_optional_str_field(item, "probe_id", context=ctx)
            rot_raw = item.get("rot_idx")
            rot_idx: int
            if rot_raw is not None:
                rot_idx = _parse_strict_nonneg_int(rot_raw, field_name="rot_idx", allow_digit_str=False)
                if "__rot" in pid:
                    tid_p, rot_part = pid.rsplit("__rot", 1)
                    tid_p = tid_p.strip()
                    rot_from_pid = _parse_strict_nonneg_int(
                        rot_part, field_name="probe_id rot suffix", allow_digit_str=True
                    )
                    if rot_from_pid != rot_idx:
                        raise ValueError(
                            f"invariance_predictions[{idx_item}] rot_idx={rot_idx} conflicts with probe_id='{pid}'."
                        )
                    if tid and tid_p and tid != tid_p:
                        raise ValueError(
                            f"invariance_predictions[{idx_item}] target_id='{tid}' conflicts with probe_id='{pid}'."
                        )
                    tid = tid or tid_p
            elif "__rot" in pid:
                tid_p, rot_part = pid.rsplit("__rot", 1)
                tid_p = tid_p.strip()
                if tid and tid_p and tid != tid_p:
                    raise ValueError(
                        f"invariance_predictions[{idx_item}] target_id='{tid}' conflicts with probe_id='{pid}'."
                    )
                tid = tid or tid_p
                rot_idx = _parse_strict_nonneg_int(rot_part, field_name="probe_id rot suffix", allow_digit_str=True)
            else:
                raise ValueError(
                    f"invariance_predictions[{idx_item}] must specify valid 'rot_idx' or 'probe_id' with '__rot<int>'."
                )
            if not tid:
                raise ValueError(f"invariance_predictions[{idx_item}] must specify a non-empty 'target_id'.")
            key = (tid, rot_idx)
            if key in probe_map:
                raise ValueError(f"Duplicate invariance_predictions entry for target_id='{tid}', rot_idx={rot_idx}.")
            probe_map[key] = item
    else:
        seen_pid_keys: set[str] = set()
        for pid_raw, item in raw_probes.items():
            if not isinstance(pid_raw, str):
                raise ValueError(
                    f"invariance_predictions dict keys must be strings, got {type(pid_raw).__name__} ({pid_raw!r})."
                )
            pid = pid_raw.strip()
            if not pid:
                raise ValueError("invariance_predictions dict contains an empty key.")
            if pid in seen_pid_keys:
                raise ValueError(f"Duplicate invariance_predictions key after whitespace stripping: '{pid}'.")
            seen_pid_keys.add(pid)
            if not isinstance(item, dict):
                raise ValueError(f"invariance_predictions['{pid}'] must be a JSON object.")
            tid = _parse_optional_str_field(item, "target_id", context=f"invariance_predictions['{pid}']")
            rot_raw = item.get("rot_idx")
            if rot_raw is not None:
                rot_idx = _parse_strict_nonneg_int(rot_raw, field_name="rot_idx", allow_digit_str=False)
                if "__rot" in pid:
                    tid_p, rot_part = pid.rsplit("__rot", 1)
                    tid_p = tid_p.strip()
                    rot_from_pid = _parse_strict_nonneg_int(
                        rot_part, field_name="probe_id rot suffix", allow_digit_str=True
                    )
                    if rot_from_pid != rot_idx:
                        raise ValueError(
                            f"invariance_predictions['{pid}'] rot_idx={rot_idx} conflicts with key '{pid}'."
                        )
                    if tid and tid_p and tid != tid_p:
                        raise ValueError(
                            f"invariance_predictions['{pid}'] target_id='{tid}' conflicts with key '{pid}'."
                        )
                    tid = tid or tid_p
            elif "__rot" in pid:
                tid_p, rot_part = pid.rsplit("__rot", 1)
                tid_p = tid_p.strip()
                if tid and tid_p and tid != tid_p:
                    raise ValueError(f"invariance_predictions['{pid}'] target_id='{tid}' conflicts with key '{pid}'.")
                tid = tid or tid_p
                rot_idx = _parse_strict_nonneg_int(rot_part, field_name="probe_id rot suffix", allow_digit_str=True)
            else:
                raise ValueError(
                    f"Invalid invariance_predictions key '{pid}': missing 'rot_idx' and '__rot<int>' suffix."
                )
            if not tid:
                raise ValueError(f"Invalid invariance_predictions entry '{pid}': missing 'target_id'.")
            key = (tid, rot_idx)
            if key in probe_map:
                raise ValueError(f"Duplicate invariance_predictions entry for target_id='{tid}', rot_idx={rot_idx}.")
            probe_map[key] = item

    probe_indices = _select_invariance_probe_indices(
        entries,
        [list(structures_by_id[e.target_id].chains) for e in entries],
    )
    n_rot = max(1, int(n_rotations))
    per_target: list[dict[str, Any]] = []

    if metadata.invariance_mode == "hardware_two_stage":
        shots = _extract_shots_from_provenance(metadata.hardware_provenance)
        if metadata.quantum_execution_mode not in STOCHASTIC_QUANTUM_MODES or shots < 1000:
            return {
                "target_id": None,
                "targets_checked": [],
                "invariance_mode": "hardware_two_stage",
                "per_target": [],
                "max_abs_score_drift": None,
                "max_abs_cmat_drift": None,
                "cmat_checked": False,
                "verified_by_harness": True,
                "passed": False,
                "error": "hardware_two_stage requires stochastic quantum_execution_mode and shots >= 1000.",
            }
        raw_repeats_doc = raw_doc.get("invariance_same_frame_repeats")
        if raw_repeats_doc is None:
            stage2_repeats_doc: dict[str, list[dict[str, Any]]] = {}
        elif not isinstance(raw_repeats_doc, dict):
            raise ValueError("'invariance_same_frame_repeats' must be a JSON object keyed by target_id.")
        else:
            stage2_repeats_doc = {}
            for r_tid_raw, r_items in raw_repeats_doc.items():
                if not isinstance(r_tid_raw, str):
                    raise ValueError(
                        f"invariance_same_frame_repeats keys must be strings, "
                        f"got {type(r_tid_raw).__name__} ({r_tid_raw!r})."
                    )
                r_tid = r_tid_raw.strip()
                if not r_tid:
                    raise ValueError("invariance_same_frame_repeats contains an empty target_id key.")
                if r_tid in stage2_repeats_doc:
                    raise ValueError(f"Duplicate invariance_same_frame_repeats key for target_id='{r_tid}'.")
                if not isinstance(r_items, list):
                    raise ValueError(f"invariance_same_frame_repeats['{r_tid}'] must be a JSON list.")
                seen_rep_indices: set[int] = set()
                validated_items: list[dict[str, Any]] = []
                for idx_r, rep_it in enumerate(r_items):
                    if not isinstance(rep_it, dict):
                        raise ValueError(f"Same-frame repeat #{idx_r} for '{r_tid}' must be an object.")
                    if "rep_idx" in rep_it:
                        parsed_rep = _parse_strict_nonneg_int(
                            rep_it["rep_idx"],
                            field_name="rep_idx",
                            allow_digit_str=False,
                        )
                        if parsed_rep in seen_rep_indices:
                            raise ValueError(
                                f"Duplicate invariance_same_frame_repeats entry for "
                                f"target_id='{r_tid}', rep_idx={parsed_rep}."
                            )
                        seen_rep_indices.add(parsed_rep)
                    validated_items.append(rep_it)
                stage2_repeats_doc[r_tid] = validated_items
        orig_artifacts_doc = raw_doc.get("premeasurement_artifacts") or {}

        for p_idx in probe_indices:
            entry = entries[p_idx]
            tid = entry.target_id
            structure = structures_by_id[tid]
            graph = graphs_by_id[tid]
            main_out = main_outputs_by_id.get(tid)
            if main_out is None:
                inv_err = (invalid_main_errors_by_id or {}).get(tid)
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": False,
                        "passed": False,
                        "reason": "invalid_main_prediction" if inv_err else "missing_main_prediction",
                        "error": inv_err or f"Missing main prediction for probe target '{tid}'.",
                    }
                )
                continue
            try:
                orig_sc, orig_cm = align_solver_output(structure, main_out)
                orig_blocks = align_block_assignments(structure, main_out)
            except (ValueError, OverflowError, TypeError) as exc:
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": False,
                        "passed": False,
                        "reason": "invalid_main_prediction",
                        "error": f"Invalid main prediction alignment for probe target '{tid}': {exc}",
                    }
                )
                continue
            is_probe_degen = (
                record_status_by_id is not None and record_status_by_id.get(tid) == "failed_degenerate"
            ) or is_constant_array(orig_sc, rel_tol=1e-12, treat_nonfinite_as_constant=True)
            if is_probe_degen:
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": bool(orig_cm is not None),
                        "passed": False,
                        "reason": "degenerate_invariance_probe",
                        "error": (
                            f"Designated invariance probe target '{tid}' has a degenerate "
                            "(constant-score) main prediction."
                        ),
                    }
                )
                continue
            orig_art_raw = orig_artifacts_doc.get(tid) if isinstance(orig_artifacts_doc, dict) else None
            if orig_art_raw is None:
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": bool(orig_cm is not None),
                        "passed": False,
                        "error": f"Missing Stage-1 premeasurement_artifacts['{tid}'].",
                    }
                )
                continue

            cmat_mismatch_flag = False
            try:
                orig_art = PreMeasurementArtifact.model_validate(orig_art_raw)
                rep_items = stage2_repeats_doc.get(tid, []) if isinstance(stage2_repeats_doc, dict) else []
                if not isinstance(rep_items, list):
                    raise ValueError(f"invariance_same_frame_repeats['{tid}'] must be a JSON list.")
                orig_repeats: list[np.ndarray] = [orig_sc]
                orig_cmats: list[np.ndarray] | None = [orig_cm] if orig_cm is not None else None
                for rep_idx, rep_it in enumerate(rep_items):
                    if not isinstance(rep_it, dict):
                        raise ValueError(f"Same-frame repeat #{rep_idx} for '{tid}' must be an object.")
                    rep_out = SolverOutput(
                        target_id=tid,
                        residue_keys=rep_it["residue_keys"],
                        residue_scores=rep_it["residue_scores"],
                        connectivity_matrix=rep_it.get("connectivity_matrix"),
                        metadata=metadata,
                    )
                    r_sc, r_cm = align_solver_output(structure, rep_out)
                    orig_repeats.append(r_sc)
                    if (orig_cmats is None) != (r_cm is None):
                        cmat_mismatch_flag = True
                        raise ValueError(
                            f"Inconsistent connectivity_matrix presence across Stage-2 repeats for '{tid}'."
                        )
                    if orig_cmats is not None and r_cm is not None:
                        orig_cmats.append(r_cm)

                s1_checks: list[dict[str, Any]] = []
                xf_runs: list[np.ndarray] = []
                xf_cmats: list[np.ndarray] | None = [] if orig_cmats is not None else None
                missing_err: str | None = None
                for rot_idx in range(n_rot):
                    p_item = probe_map.get((tid, rot_idx))
                    if p_item is None:
                        missing_err = f"Missing invariance probe prediction for '{tid}__rot{rot_idx}'."
                        break
                    xf_struct, _, _, inv_perm = make_se3_permuted_bundle(structure, graph, seed=seed, rot_idx=rot_idx)
                    xf_art_raw = p_item.get("premeasurement_artifact")
                    if xf_art_raw is None:
                        missing_err = f"Missing Stage-1 premeasurement_artifact on probe '{tid}__rot{rot_idx}'."
                        break
                    s1_checks.append(
                        verify_premeasurement_artifact_invariance(
                            orig_art, PreMeasurementArtifact.model_validate(xf_art_raw)
                        )
                    )
                    p_out = SolverOutput(
                        target_id=tid,
                        residue_keys=p_item["residue_keys"],
                        residue_scores=p_item["residue_scores"],
                        connectivity_matrix=p_item.get("connectivity_matrix"),
                        metadata=metadata,
                    )
                    x_sc, x_cm = align_solver_output(xf_struct, p_out)
                    xf_runs.append(x_sc[inv_perm])
                    if (xf_cmats is None) != (x_cm is None):
                        cmat_mismatch_flag = True
                        raise ValueError(f"Inconsistent connectivity_matrix presence on probe '{tid}__rot{rot_idx}'.")
                    if xf_cmats is not None and x_cm is not None:
                        xf_cmats.append(x_cm[np.ix_(inv_perm, inv_perm)])

                if missing_err is not None:
                    per_target.append(
                        {
                            "target_id": tid,
                            "n_chains": len(structure.chains),
                            "n_rotations": n_rot,
                            "invariance_mode": "hardware_two_stage",
                            "max_abs_score_drift": None,
                            "max_abs_cmat_drift": None,
                            "cmat_checked": bool(orig_cmats is not None),
                            "passed": False,
                            "error": missing_err,
                        }
                    )
                    continue

                s1_ok = all(bool(c.get("passed")) for c in s1_checks)
                s1_drifts = [
                    float(c["max_abs_artifact_drift"]) for c in s1_checks if c.get("max_abs_artifact_drift") is not None
                ]
                s2_res = verify_stage2_hardware_invariance(
                    orig_repeats,
                    xf_runs,
                    shots=shots,
                    block_ids=orig_blocks,
                    orig_cmats=orig_cmats,
                    xform_cmats=xf_cmats,
                )
                cmat_s2 = s2_res.get("cmat_stage2")
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "stage1": {
                            "passed": s1_ok,
                            "artifact_kind": orig_art.artifact_kind,
                            "max_abs_artifact_drift": max(s1_drifts) if s1_drifts else None,
                            "error": next((c["error"] for c in s1_checks if c.get("error")), None),
                        },
                        "stage2": s2_res,
                        "max_abs_score_drift": s2_res.get("max_abs_score_drift"),
                        "max_abs_cmat_drift": (
                            cmat_s2.get("max_abs_cmat_drift") if isinstance(cmat_s2, dict) else None
                        ),
                        "cmat_checked": bool(orig_cmats is not None and isinstance(cmat_s2, dict)),
                        "passed": bool(s1_ok and s2_res.get("passed")),
                        "error": (next((c["error"] for c in s1_checks if c.get("error")), None) or s2_res.get("error")),
                    }
                )
            except Exception as exc:
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "hardware_two_stage",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": bool(orig_cm is not None or cmat_mismatch_flag),
                        "passed": False,
                        "error": f"Invalid hardware_two_stage invariance payload for '{tid}': {exc}",
                    }
                )
    else:
        for p_idx in probe_indices:
            entry = entries[p_idx]
            tid = entry.target_id
            structure = structures_by_id[tid]
            graph = graphs_by_id[tid]
            main_out = main_outputs_by_id.get(tid)
            if main_out is None:
                inv_err = (invalid_main_errors_by_id or {}).get(tid)
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "strict_deterministic",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": False,
                        "passed": False,
                        "reason": "invalid_main_prediction" if inv_err else "missing_main_prediction",
                        "error": inv_err or f"Missing main prediction for probe target '{tid}'.",
                    }
                )
                continue

            try:
                orig_sc, orig_cm = align_solver_output(structure, main_out)
            except (ValueError, OverflowError, TypeError) as exc:
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "strict_deterministic",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": False,
                        "passed": False,
                        "reason": "invalid_main_prediction",
                        "error": f"Invalid main prediction alignment for probe target '{tid}': {exc}",
                    }
                )
                continue
            is_probe_degen = (
                record_status_by_id is not None and record_status_by_id.get(tid) == "failed_degenerate"
            ) or is_constant_array(orig_sc, rel_tol=1e-12, treat_nonfinite_as_constant=True)
            if is_probe_degen:
                per_target.append(
                    {
                        "target_id": tid,
                        "n_chains": len(structure.chains),
                        "n_rotations": n_rot,
                        "invariance_mode": "strict_deterministic",
                        "max_abs_score_drift": None,
                        "max_abs_cmat_drift": None,
                        "cmat_checked": bool(orig_cm is not None),
                        "passed": False,
                        "reason": "degenerate_invariance_probe",
                        "error": (
                            f"Designated invariance probe target '{tid}' has a degenerate "
                            "(constant-score) main prediction."
                        ),
                    }
                )
                continue
            max_drift = 0.0
            max_cmat_drift: float | None = 0.0 if orig_cm is not None else None
            cmat_checked = orig_cm is not None
            err_t: str | None = None
            score_drift_finite = True
            cmat_drift_finite = orig_cm is not None
            probes_complete = True

            for rot_idx in range(n_rot):
                p_item = probe_map.get((tid, rot_idx))
                if p_item is None:
                    probes_complete = False
                    score_drift_finite = False
                    cmat_drift_finite = False
                    err_t = f"Missing invariance probe prediction for '{tid}__rot{rot_idx}'."
                    break
                xf_struct, _, _, inv_perm = make_se3_permuted_bundle(structure, graph, seed=seed, rot_idx=rot_idx)
                try:
                    p_out = SolverOutput(
                        target_id=tid,
                        residue_keys=p_item["residue_keys"],
                        residue_scores=p_item["residue_scores"],
                        connectivity_matrix=p_item.get("connectivity_matrix"),
                        metadata=metadata,
                    )
                    xf_sc, xf_cm = align_solver_output(xf_struct, p_out)
                except Exception as exc:
                    probes_complete = False
                    score_drift_finite = False
                    cmat_drift_finite = False
                    err_t = f"Invalid invariance probe '{tid}__rot{rot_idx}': {exc}"
                    break

                with np.errstate(over="ignore", invalid="ignore"):
                    drift = float(np.max(np.abs(xf_sc[inv_perm] - orig_sc)))
                if not math.isfinite(drift):
                    probes_complete = False
                    score_drift_finite = False
                    cmat_drift_finite = False
                    err_t = "Non-finite score drift on invariance probe."
                    break
                max_drift = max(max_drift, drift)

                if (orig_cm is None) != (xf_cm is None):
                    cmat_checked = True
                    probes_complete = False
                    cmat_drift_finite = False
                    err_t = "connectivity_matrix presence mismatch between main and invariance probe."
                    break
                if orig_cm is not None and xf_cm is not None:
                    cmat_checked = True
                    with np.errstate(over="ignore", invalid="ignore"):
                        c_drift = float(np.max(np.abs(xf_cm[np.ix_(inv_perm, inv_perm)] - orig_cm)))
                    if not math.isfinite(c_drift):
                        probes_complete = False
                        cmat_drift_finite = False
                        err_t = "Non-finite connectivity_matrix drift on invariance probe."
                        break
                    max_cmat_drift = max(float(max_cmat_drift or 0.0), c_drift)

            score_ok = err_t is None and max_drift <= 1e-6
            cmat_ok = err_t is None and (max_cmat_drift is None or max_cmat_drift <= 1e-6)
            if err_t is None and not score_ok:
                err_t = f"SE(3)+permutation score drift {max_drift:.3e} > 1e-6"
            elif err_t is None and not cmat_ok and max_cmat_drift is not None:
                err_t = f"SE(3)+permutation connectivity_matrix drift {max_cmat_drift:.3e} > 1e-6"

            per_target.append(
                {
                    "target_id": tid,
                    "n_chains": len(structure.chains),
                    "n_rotations": n_rot,
                    "invariance_mode": "strict_deterministic",
                    "max_abs_score_drift": (
                        max_drift if (score_drift_finite and (probes_complete or cmat_checked)) else None
                    ),
                    "max_abs_cmat_drift": (max_cmat_drift if (cmat_drift_finite and probes_complete) else None),
                    "cmat_checked": cmat_checked,
                    "passed": bool(score_ok and cmat_ok),
                    "error": err_t,
                }
            )

    if not per_target:
        return {
            "target_id": None,
            "targets_checked": [],
            "invariance_mode": metadata.invariance_mode,
            "per_target": [],
            "max_abs_score_drift": None,
            "max_abs_cmat_drift": None,
            "cmat_checked": False,
            "verified_by_harness": True,
            "passed": False,
            "error": "No non-blind targets available for offline invariance verification.",
        }

    valid_drifts = [float(c["max_abs_score_drift"]) for c in per_target if c.get("max_abs_score_drift") is not None]
    valid_cmat_drifts = [float(c["max_abs_cmat_drift"]) for c in per_target if c.get("max_abs_cmat_drift") is not None]
    all_passed = all(bool(c.get("passed")) for c in per_target)
    errors = [c["error"] for c in per_target if c.get("error")]
    reasons = [c["reason"] for c in per_target if c.get("reason")]
    result: dict[str, Any] = {
        "target_id": per_target[0]["target_id"],
        "targets_checked": [c["target_id"] for c in per_target],
        "invariance_mode": metadata.invariance_mode,
        "per_target": per_target,
        "max_abs_score_drift": max(valid_drifts) if valid_drifts else None,
        "max_abs_cmat_drift": max(valid_cmat_drifts) if valid_cmat_drifts else None,
        "cmat_checked": any(bool(c.get("cmat_checked")) for c in per_target),
        "verified_by_harness": True,
        "passed": all_passed,
        "error": errors[0] if errors else None,
    }
    if not all_passed and reasons:
        result["reason"] = reasons[0]
    return result


def evaluate_predictions_file(
    predictions_path: str | Path,
    *,
    tier: BenchmarkTier = "tier1_dev",
    mode: Literal["fast", "full"] = "fast",
    beta: float = 0.5,
    seed: int = 42,
    require_invariance: bool = False,
    save_connectivity_dir: str | Path | None = None,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> EvaluationRunReport:
    """Evaluate a standardized predictions JSON file with exact parity to ``evaluate_solver`` (Protocol v3.5)."""
    if mode not in ("fast", "full"):
        raise ValueError(f"Invalid mode '{mode}'. Expected 'fast' or 'full'.")

    _enforce_holdout_guard(
        tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )

    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    conn_dir: Path | None = None
    if save_connectivity_dir is not None:
        conn_dir = Path(save_connectivity_dir)
        if not conn_dir.is_absolute():
            conn_dir = root / conn_dir

    pred_path = Path(predictions_path)
    if not pred_path.is_absolute():
        if not pred_path.exists():
            pred_path = root / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    raw_doc = _loads_json_no_duplicate_keys(pred_path.read_text(encoding="utf-8"))
    if not isinstance(raw_doc, dict) or "metadata" not in raw_doc or "predictions" not in raw_doc:
        raise ValueError("Predictions JSON must be an object containing 'metadata' and 'predictions' keys.")

    manifest, manifest_sha, manifest_hashes = _load_and_verify_tier_manifest(root, tier)
    metadata = SolverMetadata.model_validate(raw_doc["metadata"])
    validate_external_predictions_provenance(
        raw_doc,
        metadata,
        expected_manifest_sha=manifest_sha,
        expected_beta=beta,
        require_invariance=require_invariance,
    )
    pred_list = raw_doc["predictions"]
    if not isinstance(pred_list, list):
        raise ValueError("'predictions' must be a JSON list of per-target prediction objects.")

    preds_by_target: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(pred_list):
        if not isinstance(item, dict):
            raise ValueError(
                f"Offline predictions JSON 'predictions[{idx}]' must be a JSON object (dict), "
                f"got {type(item).__name__}."
            )
        raw_tid = item.get("target_id")
        if not isinstance(raw_tid, str) or not raw_tid.strip():
            raise ValueError(
                f"Offline predictions JSON 'predictions[{idx}].target_id' must be a non-empty string, got {raw_tid!r}."
            )
        tid = raw_tid.strip()
        if tid in preds_by_target:
            raise ValueError(f"Duplicate target_id '{tid}' in offline predictions JSON 'predictions' list.")
        preds_by_target[tid] = item

    git_sha, git_dirty = _git_provenance(root)

    records: list[TargetEvalRecord] = []
    structures_by_id: dict[str, CleanedStructure] = {}
    graphs_by_id: dict[str, GraphBundle] = {}
    main_outputs_by_id: dict[str, SolverOutput] = {}
    invalid_main_errors_by_id: dict[str, str] = {}

    for entry in manifest.entries:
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
        structures_by_id[entry.target_id] = structure
        graphs_by_id[entry.target_id] = graph

        item = preds_by_target.get(entry.target_id)
        solver_out: SolverOutput | None = None
        err_msg: str | None = None
        item_rt: float = 0.0
        if item is None:
            err_msg = f"Missing prediction for target_id '{entry.target_id}' (fixed full denominator)."
        else:
            try:
                raw_rt = item.get("runtime_sec")
                if raw_rt is None:
                    parsed_rt = 0.0
                else:
                    if isinstance(raw_rt, (bool, np.bool_)):
                        raise ValueError("runtime_sec must be a finite non-negative float, not bool.")
                    parsed_rt = float(raw_rt)
                    if not math.isfinite(parsed_rt) or parsed_rt < 0.0:
                        raise ValueError(f"runtime_sec must be finite and non-negative, got {raw_rt!r}.")
                solver_out = SolverOutput(
                    target_id=str(item["target_id"]),
                    residue_keys=item["residue_keys"],
                    residue_scores=item["residue_scores"],
                    connectivity_matrix=item.get("connectivity_matrix"),
                    block_assignments=item.get("block_assignments"),
                    compute_breakdown=item.get("compute_breakdown"),
                    metadata=metadata,
                    runtime_sec=parsed_rt,
                )
                item_rt = parsed_rt
                main_outputs_by_id[entry.target_id] = solver_out
            except Exception as exc:
                item_rt = 0.0
                err_msg = f"Invalid prediction payload for '{entry.target_id}': {exc}"
                invalid_main_errors_by_id[entry.target_id] = err_msg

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
            save_connectivity_dir=conn_dir,
            raw_atoms=raw_atoms,
        )
        records.append(rec)

    verified_invariance: dict[str, Any] | None = None
    if raw_doc.get("invariance_predictions") is not None:
        verified_invariance = _verify_offline_invariance_predictions(
            raw_doc,
            metadata,
            entries=manifest.entries,
            structures_by_id=structures_by_id,
            graphs_by_id=graphs_by_id,
            main_outputs_by_id=main_outputs_by_id,
            invalid_main_errors_by_id=invalid_main_errors_by_id,
            record_status_by_id={r.target_id: r.status for r in records},
            seed=seed,
            n_rotations=2,
        )
        if require_invariance and not bool(verified_invariance.get("passed")):
            raise ValueError(
                f"Offline SE(3)+permutation invariance verification failed: {verified_invariance.get('error')}"
            )

    aggregate_summary, covariate_breakdowns = _summarize_records(records)
    report = EvaluationRunReport(
        harness_version=HARNESS_VERSION,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit_sha=git_sha,
        git_dirty=git_dirty,
        tier=tier,
        eval_mode=mode,
        nulls_mode="offline_omitted" if mode == "full" else "not_run",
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
        invariance_check=verified_invariance,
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
