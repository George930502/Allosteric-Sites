"""End-to-end solver evaluation runner, cross-environment export/import, and scaffolding.

Architectural invariant:
- ``evalpipe`` NEVER statically imports ``allostery`` or ``submissions``.
- Solvers are loaded dynamically via ``importlib`` from ``path/to/file.py:ClassName``
  or ``pkg.module:ClassName`` specs.
- Zero ground-truth leakage: solvers receive ONLY cleaned apo ``CleanedStructure``,
  ``GraphBundle``, ``orthosteric_keys``, and ``seed``.
- Fixed Full Denominator: solver failures or mismatched residue keys are NEVER dropped;
  they are scored ``status="failed"`` with ``pr_auc=0.0``, ``auroc=0.5``, ``max_ji_top5=0.0``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.util
import json
import math
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial import cKDTree

from evalpipe.contract import (
    AllostericSolver,
    BenchmarkTier,
    EvaluationRunReport,
    SolverMetadata,
    SolverOutput,
    SpecificityReport,
    SpecificityTargetRecord,
    TargetEvalRecord,
)
from evalpipe.controls import (
    _build_surface_adjacency,
    _grow_bfs_patch_deterministic,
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
    build_structural_graph,
    compute_preprocessing_covariates,
    load_and_clean_structure,
    parse_mmcif_atoms,
)
from evalpipe.manifests import (
    _kabsch_weighted,
    align_sequences_nw,
    compute_sha256,
    load_manifest,
    verify_manifest_hashes,
)
from evalpipe.metrics import (
    compute_auroc,
    compute_enrichment_factor,
    compute_pr_auc,
    evaluate_top5_hits,
    validate_connectivity_matrix,
)
from evalpipe.models import BenchmarkEntry, TierManifest
from evalpipe.projection import build_surface_and_distal_mask, project_cleaned_structure

HARNESS_VERSION: str = "0.4.0"

MANIFEST_REL_PATHS: dict[str, str] = {
    "tier1_dev": "data/benchmarks/tier1_dev.json",
    "tier2_holdout": "data/benchmarks/tier2_holdout.json",
    "tier3_challenge": "data/benchmarks/tier3_challenge.json",
    "aux_rigid_negatives": "data/benchmarks/aux_rigid_negatives.json",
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
        raise ValueError(
            f"Unknown tier '{tier}'. Valid tiers: {sorted(MANIFEST_REL_PATHS.keys())}"
        )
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
    """Verify manifest_hashes.json (4/4 OK) and load the requested tier manifest."""
    hashes_path = root / "data" / "benchmarks" / "manifest_hashes.json"
    if not hashes_path.exists():
        raise FileNotFoundError(f"Missing manifest hashes file: {hashes_path}")

    verify_results = verify_manifest_hashes(hashes_path, base_dir=root)
    if not verify_results or not all(verify_results.values()):
        failed = [k for k, ok in verify_results.items() if not ok]
        raise RuntimeError(
            f"Benchmark manifest hash verification failed ({sum(verify_results.values())}/{len(verify_results)} OK): {failed}"
        )

    raw_hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    manifest_hashes = {str(k): str(v) for k, v in raw_hashes.items()}
    rel_path = MANIFEST_REL_PATHS[tier]
    manifest_path = root / rel_path
    manifest_sha = manifest_hashes.get(rel_path) or compute_sha256(manifest_path)
    manifest = load_manifest(manifest_path)
    return manifest, manifest_sha, manifest_hashes


def _entry_seq_bounds(entry: BenchmarkEntry) -> tuple[int | None, int | None]:
    """Return canonical sequence bounds for scope-restricted Tier 3 entries."""
    if entry.target_id == "MYH7_official_5TBY" or entry.apo_pdb.upper() == "5TBY":
        return 1, 780
    if entry.target_id == "BCR_ABL1_control_kinase_only":
        return 242, 513
    return None, None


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
        raise ValueError(
            f"Invalid solver spec '{spec}'. Both module/file path and ClassName must be non-empty."
        )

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
        raise TypeError(
            f"Loaded solver '{spec}' has invalid metadata (must be evalpipe.contract.SolverMetadata)."
        )
    return obj, source_sha256


def _align_solver_output(
    structure: CleanedStructure,
    output: SolverOutput,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Verify exact residue-key bijection and align scores (and optional matrix) to structure order."""
    expected_keys = [r.key for r in structure.residues]
    n = len(expected_keys)
    if len(output.residue_keys) != n:
        raise ValueError(
            f"Solver returned {len(output.residue_keys)} residue_keys, expected {n}."
        )
    if output.residue_keys == expected_keys:
        scores = np.asarray(output.residue_scores, dtype=np.float64)
        c_mat = (
            np.asarray(output.connectivity_matrix, dtype=np.float64)
            if output.connectivity_matrix is not None
            else None
        )
        return scores, c_mat

    out_key_to_idx: dict[str, int] = {}
    for idx, k in enumerate(output.residue_keys):
        if k in out_key_to_idx:
            raise ValueError(f"Solver returned duplicate residue_key '{k}'.")
        out_key_to_idx[k] = idx

    missing = [k for k in expected_keys if k not in out_key_to_idx]
    if missing:
        raise ValueError(
            f"Solver residue_keys missing {len(missing)} expected keys (e.g. {missing[:3]})."
        )

    perm = [out_key_to_idx[k] for k in expected_keys]
    scores = np.asarray([output.residue_scores[i] for i in perm], dtype=np.float64)
    c_mat = None
    if output.connectivity_matrix is not None:
        raw_c = np.asarray(output.connectivity_matrix, dtype=np.float64)
        c_mat = raw_c[np.ix_(perm, perm)]
    return scores, c_mat


def _run_solver_with_timeout(
    solver: AllostericSolver,
    structure: CleanedStructure,
    graph: GraphBundle,
    ortho_keys: list[str],
    *,
    seed: int,
    timeout_sec: float = 900.0,
) -> SolverOutput:
    """Invoke ``solver.solve(...)`` under a uniform SIGALRM wall-clock timeout (H-03)."""
    use_alarm = (
        timeout_sec > 0.0
        and math.isfinite(timeout_sec)
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not use_alarm:
        return solver.solve(structure, graph, ortho_keys, seed=seed)

    def _alarm_handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Solver exceeded harness timeout_sec={timeout_sec:.1f}s")

    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_sec))
    try:
        return solver.solve(structure, graph, ortho_keys, seed=seed)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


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
        "target_dist_A",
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
    """Keep all 4 axes of connectivity validation without large per-residue vectors."""
    axis4 = dict(raw.get("axis4", {}))
    axis4.pop("cfb_scores", None)
    return {
        "n_residues": raw.get("n_residues"),
        "n_nonfinite": raw.get("n_nonfinite"),
        "axis1": raw.get("axis1"),
        "axis2": raw.get("axis2"),
        "axis3": raw.get("axis3"),
        "axis4": axis4,
        "all_axes_passed": raw.get("all_axes_passed"),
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
    n_replicates: int = 5,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Run Nulls N1, N2, and (if orthosteric-seeded) N4 diagnostics in full mode (H-03, H-10, H-15)."""
    nulls_out: dict[str, Any] = {}
    allo_set = set(entry.allosteric_residues_distal or entry.allosteric_residues)
    secondary_set = set(entry.known_secondary_allosteric_residues) - allo_set
    secondary_mask = np.asarray(
        [r.key in secondary_set for r in structure.residues], dtype=bool
    )
    labels_all = np.asarray([1 if r.key in allo_set else 0 for r in structure.residues], dtype=int)

    def _score_null_pr_auc(
        g_mod: GraphBundle, ortho_override: list[str]
    ) -> tuple[float | None, bool]:
        if solver is None:
            return None, False
        try:
            out = _run_solver_with_timeout(
                solver,
                structure,
                g_mod,
                list(ortho_override),
                seed=seed,
                timeout_sec=timeout_sec,
            )
            out_valid = SolverOutput.model_validate(out)
            sc, _ = _align_solver_output(structure, out_valid)
            # Protocol v3.3 (F-RT-09, H-10): Always mask the TRUE orthosteric site AND
            # known secondary allosteric residues so nulls share the exact distal denominator.
            proj = project_cleaned_structure(structure, sc, ortho_keys=entry.orthosteric_residues)
            dmask = np.asarray(proj.distal_mask, dtype=bool) & (~secondary_mask)
            d_scores = np.asarray(proj.per_residue_scores, dtype=float)[dmask]
            d_labels = labels_all[dmask]
            return compute_pr_auc(d_scores, d_labels), False
        except Exception:
            return None, True

    # Protocol v3.3 (F-H2): Run canonical GraphBundle nulls N1/N2 ONLY for live solvers
    # that actually consume GraphBundle (not custom-graph Track B or sanity controls).
    run_graph_nulls = (
        solver is not None
        and (not solver.metadata.uses_custom_graph)
        and (solver.metadata.paradigm != "sanity_control")
    )
    if not run_graph_nulls:
        na_null = {
            "n_replicates": 0,
            "mean_pr_auc": None,
            "evaluated": False,
            "not_applicable_reason": "ignores canonical GraphBundle",
        }
        nulls_out["N1_maslov_sneppen"] = dict(na_null)
        nulls_out["N2_distance_shell_shuffle"] = dict(na_null)
    else:
        # N1: Maslov-Sneppen degree-preserving rewiring
        n1_mats = null_n1_maslov_sneppen(
            graph.weight_matrix,
            graph.backbone_mask,
            n_replicates=n_replicates,
            swaps_per_edge=2,
            seed=seed,
        )
        n1_pr_aucs: list[float] = []
        n1_failed = 0
        for w_rep in n1_mats:
            g_rep = dataclasses.replace(graph, weight_matrix=w_rep)
            val, failed = _score_null_pr_auc(g_rep, entry.orthosteric_residues)
            if failed:
                n1_failed += 1
            elif val is not None:
                n1_pr_aucs.append(val)
        nulls_out["N1_maslov_sneppen"] = {
            "n_replicates": len(n1_mats),
            "n_null_ok": len(n1_pr_aucs),
            "n_null_failed": n1_failed,
            "mean_pr_auc": float(np.mean(n1_pr_aucs)) if n1_pr_aucs else None,
            "evaluated": bool(n1_pr_aucs),
        }

        # N2: Distance-shell weight shuffle
        n2_mats = null_n2_distance_shell_shuffle(
            graph.weight_matrix,
            structure.ca_dmat,
            graph.backbone_mask,
            shell_width=1.0,
            n_replicates=n_replicates,
            seed=seed + 100,
        )
        n2_pr_aucs: list[float] = []
        n2_failed = 0
        for w_rep in n2_mats:
            g_rep = dataclasses.replace(graph, weight_matrix=w_rep)
            val, failed = _score_null_pr_auc(g_rep, entry.orthosteric_residues)
            if failed:
                n2_failed += 1
            elif val is not None:
                n2_pr_aucs.append(val)
        nulls_out["N2_distance_shell_shuffle"] = {
            "n_replicates": len(n2_mats),
            "n_null_ok": len(n2_pr_aucs),
            "n_null_failed": n2_failed,
            "mean_pr_auc": float(np.mean(n2_pr_aucs)) if n2_pr_aucs else None,
            "evaluated": bool(n2_pr_aucs),
        }

    # N4: Random-seed patches (only when orthosteric-seeded)
    uses_seed = solver.metadata.uses_orthosteric_seed if solver is not None else False
    if uses_seed and ortho_idx:
        surf_indices = [i for i, flag in enumerate(surface_mask) if flag]
        n4_res = null_n4_random_seed_patches(
            surf_indices,
            structure.ca_coords,
            structure.ca_neighbors_10a_array,
            ortho_idx,
            allo_idx,
            n_replicates=n_replicates,
            seed=seed + 200,
        )
        n4_pr_aucs: list[float] = []
        n4_failed = 0
        for patch in n4_res["patches"]:
            patch_keys = [structure.residues[i].key for i in patch]
            val, failed = _score_null_pr_auc(graph, patch_keys)
            if failed:
                n4_failed += 1
            elif val is not None:
                n4_pr_aucs.append(val)
        nulls_out["N4_random_seed_patches"] = {
            "n_replicates": int(n4_res["n_patches"]),
            "n_null_ok": len(n4_pr_aucs),
            "n_null_failed": n4_failed,
            "mean_pr_auc": float(np.mean(n4_pr_aucs)) if n4_pr_aucs else None,
            "evaluated": bool(n4_pr_aucs),
        }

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
    """Extract per-instance holo allosteric ligand heavy atoms aligned to the apo frame (H-18, H-12).

    Groups ligand atoms by ``(auth_asym_id, auth_seq_id, ins_code, comp_id)`` so
    multi-copy symmetric ligands never collapse to an empty oligomer center.
    Performs global Kabsch alignment on 1-to-1 chain matches, per-subunit Kabsch
    alignment across symmetric ``_asm1.cif`` biological assembly copies (``A``,
    ``A-2``, ...), and Needleman-Wunsch sequence-aligned chain matching when holo
    and apo chain IDs differ (e.g., ``holo_chains=['R']`` vs. apo chains).

    Returns ``None`` cleanly on ligand-free targets (e.g., 5TBY, 1NKP), blind/negative
    entries, or when the holo mmCIF is absent.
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

        # Group holo polymer atoms & Cα records by chain, and ligand atoms by instance key.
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
                lig_instances_raw.setdefault(
                    (ch, a["seq"], a["ins_code"], comp), []
                ).append(xyz)

        if not lig_instances_raw or not holo_prot_pts_by_chain:
            return None

        # Build per-chain protein KD-trees to find contacting ligand instances and their host chains.
        chain_trees: dict[str, cKDTree] = {
            ch: cKDTree(np.asarray(pts, dtype=np.float64))
            for ch, pts in holo_prot_pts_by_chain.items()
            if pts
        }
        if not chain_trees:
            return None

        contacting_instances: list[tuple[np.ndarray, str]] = []
        best_overall: tuple[float, np.ndarray, str] | None = None
        for inst_key in sorted(lig_instances_raw.keys()):
            inst_arr = np.asarray(lig_instances_raw[inst_key], dtype=np.float64).reshape(-1, 3)
            # Identify the primary host holo chain (most heavy-atom contacts <= 4.5 A,
            # tie-breaking by minimum heavy-atom distance then chain ID).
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

        # Sort holo Cα records per chain and group apo Cα records per chain.
        holo_chain_res: dict[str, list[tuple[str, str, np.ndarray]]] = {}
        for ch, items in holo_ca_grouped.items():
            items.sort(key=lambda t: (t[0], t[1]))
            holo_chain_res[ch] = [(f"{seq}{ins}", aa1, xyz) for seq, ins, aa1, xyz in items]

        apo_chain_res: dict[str, list[tuple[str, str, np.ndarray]]] = {}
        for idx_a, res_a in enumerate(apo_structure.residues):
            tok = f"{res_a.auth_seq_id}{res_a.ins_code}"
            aa1 = AA3_TO_1.get(res_a.comp, "X")
            apo_chain_res.setdefault(res_a.chain, []).append(
                (tok, aa1, apo_structure.ca_coords[idx_a])
            )

        # Unified per-subunit homologous Kabsch projection (H-18):
        # Maps every ligand instance from its primary host holo chain onto ALL homologous
        # apo chains (seq_id >= 0.70 OR exact/assembly-prefix match with seq_id >= 0.50;
        # falling back to best seq_id >= 0.50 chain when renamed), handling 1-to-1 monomers,
        # swapped homodimer chains (e.g. 6BL1 A<->B), AU homodimers (apo=['A','B'] vs holo=['A']),
        # biological assemblies (_asm1.cif: A, A-2, ...), and renamed chains (8JXS R->A).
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
                rot, trans = _kabsch_weighted(mh, ma)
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
    failure_status: Literal["failed", "timeout"] = "failed",
    mode: Literal["fast", "full"],
    seed: int,
    base_dir: Path,
    solver: AllostericSolver | None = None,
    timeout_sec: float = 900.0,
) -> TargetEvalRecord:
    """Run the canonical downstream evaluation pipeline for one target.

    Shared by BOTH ``evaluate_solver`` and ``evaluate_predictions_file`` to guarantee
    bit-for-bit parity.
    """
    is_blind = entry.stratum in ("blind", "rigid_negative") or len(entry.allosteric_residues) == 0
    allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
    ortho_idx = [
        structure.key_to_idx[k] for k in entry.orthosteric_residues if k in structure.key_to_idx
    ]
    allo_idx = [structure.key_to_idx[k] for k in allo_keys if k in structure.key_to_idx]

    cluster = entry.homolog_cluster if entry.homolog_cluster else entry.uniprot_id
    covariates = compute_preprocessing_covariates(
        structure,
        base_dir / entry.apo_cif_path,
        allo_keys,
        entry.orthosteric_residues,
        entry_notes=entry.notes,
        homolog_cluster=cluster,
    )

    # Pre-compute distal mask & prevalence so even failed targets keep denominator metadata.
    # Protocol v3.3 (F-H6, H-10): unpack distal_mask_arr and exclude known secondary
    # allosteric residues from negative evaluation while logging n_secondary_masked.
    distal_mask_arr, _, eligible_mask_arr = build_surface_and_distal_mask(
        structure.ca_coords,
        structure.heavy_atoms_by_idx,
        structure.rsasa_array,
        structure.ca_neighbors_10a_array,
        ortho_idx,
    )
    allo_set = set(allo_keys)
    secondary_set = set(entry.known_secondary_allosteric_residues) - allo_set
    secondary_mask = np.asarray(
        [r.key in secondary_set for r in structure.residues], dtype=bool
    )
    secondary_idx = [i for i, flag in enumerate(secondary_mask) if flag]
    eval_distal_mask = distal_mask_arr & (~secondary_mask)
    n_secondary_masked = int(np.sum(distal_mask_arr & secondary_mask))

    n_distal_eligible = int(np.sum(eval_distal_mask))
    covariates["n_surface_eligible"] = int(np.sum(eligible_mask_arr))
    covariates["n_secondary_masked"] = n_secondary_masked
    labels_all = np.asarray([1 if r.key in allo_set else 0 for r in structure.residues], dtype=int)
    n_allo_distal = int(np.sum(labels_all[eval_distal_mask])) if not is_blind else 0
    pi_p = (
        float(n_allo_distal / n_distal_eligible)
        if (not is_blind and n_distal_eligible > 0)
        else None
    )

    aligned_scores: np.ndarray | None = None
    aligned_cmat: np.ndarray | None = None
    runtime_sec = 0.0
    if output is not None and error_message is None:
        try:
            validated = SolverOutput.model_validate(output)
            aligned_scores, aligned_cmat = _align_solver_output(structure, validated)
            runtime_sec = float(validated.runtime_sec)
        except Exception as exc:
            error_message = f"SolverOutput validation/alignment failed: {exc}"

    # Protocol v3.3 (F-RT-11, H-04): Enforce non-degeneracy strictly on the distal
    # evaluation pool (eval_distal_mask), closing the ortho-only non-zero loophole.
    resolved_fail_status: Literal["failed", "timeout", "failed_degenerate"] = failure_status
    if error_message is None and aligned_scores is not None and not is_blind:
        distal_gate_scores = aligned_scores[eval_distal_mask]
        if (
            distal_gate_scores.size == 0
            or not bool(np.all(np.isfinite(distal_gate_scores)))
            or float(np.ptp(distal_gate_scores)) <= 1e-12
        ):
            error_message = (
                "Degenerate distal score vector (non-finite or distal ptp <= 1e-12; "
                "scored identically to failure)."
            )
            resolved_fail_status = "failed_degenerate"

    has_holo_ligand = bool(
        not is_blind and entry.holo_cif_path and entry.allosteric_ligand_comp
    )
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
            ef_5pct=None if is_blind else 0.0,
            ef_10pct=None if is_blind else 0.0,
            max_ji_top5=None if is_blind else 0.0,
            top1_hit=None if is_blind else False,
            top3_hit=None if is_blind else False,
            top5_hit=None if is_blind else False,
            top1_any_overlap=None if is_blind else False,
            top3_any_overlap=None if is_blind else False,
            top5_any_overlap=None if is_blind else False,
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
    )

    # Connectivity matrix validation: run for blind targets whenever emitted, and in full mode.
    conn_val: dict[str, Any] | None = None
    if aligned_cmat is not None and (mode == "full" or is_blind):
        raw_conn = validate_connectivity_matrix(
            aligned_cmat,
            structure.ca_dmat,
            ortho_idx,
            allo_idx,
            contact_adj=graph.noncovalent_mask | graph.backbone_mask,
            backbone_mask=graph.backbone_mask,
            residue_keys=[r.key for r in structure.residues],
        )
        conn_val = _summarize_connectivity_validation(raw_conn)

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
    ca_coords_by_key = {
        r.key: structure.ca_coords[i] for i, r in enumerate(structure.residues)
    }
    hits = evaluate_top5_hits(
        proj.sites,
        allo_keys,
        holo_ligand_atoms=holo_lig_atoms,
        true_sites=entry.allosteric_sites,
        ca_coords_by_key=ca_coords_by_key,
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
            [structure.key_to_idx[k] for k in s if k in structure.key_to_idx]
            for s in entry.allosteric_sites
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
            timeout_sec=timeout_sec,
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
        ef_5pct=float(ef_5pct),
        ef_10pct=float(ef_10pct),
        max_ji_top5=float(hits["max_ji_top5"]),
        top1_hit=bool(hits["top1_hit"]),
        top3_hit=bool(hits["top3_hit"]),
        top5_hit=bool(hits["top5_hit"]),
        top1_any_overlap=bool(hits["top1_any_overlap"]),
        top3_any_overlap=bool(hits["top3_any_overlap"]),
        top5_any_overlap=bool(hits["top5_any_overlap"]),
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


def _run_se3_permutation_invariance_check(
    solver: AllostericSolver,
    structure: CleanedStructure,
    graph: GraphBundle,
    entry: BenchmarkEntry,
    orig_scores: np.ndarray,
    *,
    seed: int,
    n_rotations: int = 2,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Check SE(3) rigid-body rotation+translation and residue-order permutation invariance."""
    n = len(structure.residues)
    max_drift = 0.0
    for rot_idx in range(max(1, int(n_rotations))):
        rng = np.random.default_rng(seed + 9999 + rot_idx * 101)
        # Deterministic proper rotation matrix R in SO(3)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        rot = q
        trans = np.array([13.7 + rot_idx * 5.1, -24.2 - rot_idx * 3.3, 8.9 + rot_idx * 2.7], dtype=np.float64)

        perm = rng.permutation(n)
        inv_perm = np.empty(n, dtype=np.int64)
        inv_perm[perm] = np.arange(n)

        def _xform_pt(pt: np.ndarray, _rot: np.ndarray = rot, _trans: np.ndarray = trans) -> np.ndarray:
            return pt @ _rot.T + _trans

        new_residues = []
        for old_i in perm:
            r = structure.residues[int(old_i)]
            ca_new = _xform_pt(np.asarray(r.ca_xyz, dtype=np.float64))
            cb_new = _xform_pt(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
            new_residues.append(
                r.model_copy(
                    update={
                        "ca_xyz": (float(ca_new[0]), float(ca_new[1]), float(ca_new[2])),
                        "cb_or_centroid_xyz": (float(cb_new[0]), float(cb_new[1]), float(cb_new[2])),
                    }
                )
            )

        new_heavy = [
            [(atom_name, elem, _xform_pt(xyz)) for atom_name, elem, xyz in structure.heavy_atoms_by_idx[int(old_i)]]
            for old_i in perm
        ]
        new_struct = CleanedStructure(
            pdb_id=structure.pdb_id,
            cif_path="<in-memory-transformed>",
            chains=list(structure.chains),
            method=structure.method,
            resolution_A=structure.resolution_A,
            title=structure.title,
            resolution_tier=structure.resolution_tier,
            b_factor_valid=structure.b_factor_valid,
            b_factor_reason=structure.b_factor_reason,
            stripped_het_counts=dict(structure.stripped_het_counts),
            residues=new_residues,
            ca_coords=_xform_pt(structure.ca_coords[perm]),
            cb_coords=_xform_pt(structure.cb_coords[perm]),
            rsasa_array=structure.rsasa_array[perm].copy(),
            ca_neighbors_10a_array=structure.ca_neighbors_10a_array[perm].copy(),
            z_b_array=structure.z_b_array[perm].copy(),
            ca_dmat=structure.ca_dmat[np.ix_(perm, perm)].copy(),
            key_to_idx={r.key: idx for idx, r in enumerate(new_residues)},
            heavy_atoms_by_idx=new_heavy,
        )
        new_graph = GraphBundle(
            resolution_tier=graph.resolution_tier,
            n_residues=graph.n_residues,
            beta=graph.beta,
            backbone_mask=graph.backbone_mask[np.ix_(perm, perm)].copy(),
            noncovalent_mask=graph.noncovalent_mask[np.ix_(perm, perm)].copy(),
            eps_matrix=graph.eps_matrix[np.ix_(perm, perm)].copy(),
            weight_matrix=graph.weight_matrix[np.ix_(perm, perm)].copy(),
            heavy_atom_edge_count=graph.heavy_atom_edge_count,
            edge_class_counts=dict(graph.edge_class_counts),
        )

        try:
            out = _run_solver_with_timeout(
                solver,
                new_struct,
                new_graph,
                list(entry.orthosteric_residues),
                seed=seed,
                timeout_sec=timeout_sec,
            )
            validated = SolverOutput.model_validate(out)
            xform_scores_in_new_order, _ = _align_solver_output(new_struct, validated)
            xform_scores_orig_order = xform_scores_in_new_order[inv_perm]
            drift = float(np.max(np.abs(xform_scores_orig_order - orig_scores)))
            if not math.isfinite(drift):
                return {
                    "target_id": entry.target_id,
                    "n_chains": len(structure.chains),
                    "n_rotations": int(n_rotations),
                    "max_abs_score_drift": None,
                    "passed": False,
                    "error": "Non-finite score drift",
                }
            max_drift = max(max_drift, drift)
        except Exception as exc:
            return {
                "target_id": entry.target_id,
                "n_chains": len(structure.chains),
                "n_rotations": int(n_rotations),
                "max_abs_score_drift": None,
                "passed": False,
                "error": str(exc),
            }

    return {
        "target_id": entry.target_id,
        "n_chains": len(structure.chains),
        "n_rotations": int(n_rotations),
        "max_abs_score_drift": max_drift,
        "passed": bool(math.isfinite(max_drift) and max_drift <= 1e-6),
        "error": None,
    }


def _summarize_records(records: list[TargetEvalRecord]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute aggregate_summary (overall/preformed/cryptic/by_archetype/by_resolution_tier) and covariate_breakdowns."""

    def _agg(subset: list[TargetEvalRecord]) -> dict[str, Any]:
        scored = [r for r in subset if r.pr_auc is not None and r.auroc is not None]
        if not scored:
            return {
                "n": 0,
                "n_failed": sum(1 for r in subset if r.status not in ("ok", "blind_predicted")),
                "n_timeout": sum(1 for r in subset if r.status == "timeout"),
                "n_failed_degenerate": sum(1 for r in subset if r.status == "failed_degenerate"),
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
                "dca_hit_4a_rate": None,
                "dcc_hit_10a_rate": None,
                "n_holo_evaluated": 0,
                "mean_runtime_sec": float(np.mean([r.runtime_sec for r in subset])) if subset else 0.0,
            }
        pr_vals = [float(r.pr_auc) for r in scored]
        dca_vals = [1.0 if r.dca_hit_4a else 0.0 for r in scored if r.dca_hit_4a is not None]
        dcc_vals = [1.0 if r.dcc_hit_10a else 0.0 for r in scored if r.dcc_hit_10a is not None]
        return {
            "n": len(scored),
            "n_failed": sum(1 for r in scored if r.status not in ("ok", "blind_predicted")),
            "n_timeout": sum(1 for r in scored if r.status == "timeout"),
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
            "top1_any_overlap_rate": float(
                np.mean([1.0 if r.top1_any_overlap else 0.0 for r in scored])
            ),
            "top3_any_overlap_rate": float(
                np.mean([1.0 if r.top3_any_overlap else 0.0 for r in scored])
            ),
            "top5_any_overlap_rate": float(
                np.mean([1.0 if r.top5_any_overlap else 0.0 for r in scored])
            ),
            "dca_hit_4a_rate": float(np.mean(dca_vals)) if dca_vals else None,
            "dcc_hit_10a_rate": float(np.mean(dcc_vals)) if dcc_vals else None,
            "n_holo_evaluated": len(dca_vals),
            "mean_runtime_sec": float(np.mean([r.runtime_sec for r in scored])),
        }

    def _agg_cluster_collapsed(subset: list[TargetEvalRecord]) -> dict[str, Any]:
        """Protocol v3.3 (F-H4 / F-RT-03): Stratum-pure family-cluster-collapsed equal-weight aggregate."""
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
            # Protocol v3.3 (F-RT-03): Collapse by (homolog_cluster, stratum) to guarantee
            # strict stratum purity and order-invariance on mixed-stratum clusters.
            cid = f"{base_cid}::{r.stratum}"
            clusters.setdefault(cid, []).append(r)

        def _cmean(fn: Any) -> float:
            vals = [float(np.mean([fn(r) for r in recs])) for recs in clusters.values()]
            return float(np.mean(vals))

        return {
            "n_clusters": len(clusters),
            "n_targets": len(scored),
            "multi_member_clusters": {
                cid: len(recs) for cid, recs in clusters.items() if len(recs) > 1
            },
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
        arch: _agg([r for r in non_blind if r.archetype == arch])
        for arch in sorted({r.archetype for r in non_blind})
    }
    by_resolution_tier = {
        rt: _agg([r for r in non_blind if r.resolution_tier == rt])
        for rt in sorted({r.resolution_tier for r in non_blind})
    }

    n_failed_degenerate_total = sum(1 for r in records if r.status == "failed_degenerate")
    aggregate = {
        "overall": _agg(non_blind),
        "cluster_collapsed": _agg_cluster_collapsed(non_blind),
        "preformed": _agg(preformed),
        "cryptic": _agg(cryptic),
        "by_archetype": by_archetype,
        "by_resolution_tier": by_resolution_tier,
        "n_failed": sum(1 for r in records if r.status not in ("ok", "blind_predicted")),
        "n_timeout": sum(1 for r in records if r.status == "timeout"),
        "n_failed_degenerate": n_failed_degenerate_total,
        "n_degenerate": n_failed_degenerate_total,
        "n_blind": sum(1 for r in records if r.stratum in ("blind", "rigid_negative")),
        "mean_runtime_sec": float(np.mean([r.runtime_sec for r in records])) if records else 0.0,
    }

    covariate_breakdowns = {
        "by_archetype": by_archetype,
        "by_resolution_tier": by_resolution_tier,
        "assembly_truncated": {
            "true": _agg([r for r in non_blind if r.covariates.get("assembly_truncated") is True]),
            "false": _agg([r for r in non_blind if r.covariates.get("assembly_truncated") is False]),
        },
        "stripped_metal_or_cofactor": {
            "true": _agg(
                [r for r in non_blind if r.covariates.get("stripped_metal_or_cofactor") is True]
            ),
            "false": _agg(
                [r for r in non_blind if r.covariates.get("stripped_metal_or_cofactor") is False]
            ),
        },
        "has_organic_cosolvent_in_pocket": {
            "true": _agg(
                [r for r in non_blind if r.covariates.get("has_organic_cosolvent_in_pocket") is True]
            ),
            "false": _agg(
                [r for r in non_blind if r.covariates.get("has_organic_cosolvent_in_pocket") is False]
            ),
        },
        "FBPase_class1": {
            "in_cluster": _agg(
                [r for r in non_blind if r.covariates.get("homolog_cluster") == "FBPase_class1"]
            ),
            "outside_cluster": _agg(
                [r for r in non_blind if r.covariates.get("homolog_cluster") != "FBPase_class1"]
            ),
        },
    }
    return aggregate, covariate_breakdowns


def evaluate_solver(
    solver: AllostericSolver,
    *,
    tier: BenchmarkTier = "tier1_dev",
    mode: Literal["fast", "full"] = "fast",
    beta: float = 0.5,
    seed: int = 42,
    timeout_sec: float = 900.0,
    verify_invariance: bool = False,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    solver_spec: str = "",
    solver_sha256: str = "",
    output_path: str | Path | None = None,
) -> EvaluationRunReport:
    """Evaluate an ``AllostericSolver`` blindly on a locked benchmark tier."""
    if mode not in ("fast", "full"):
        raise ValueError(f"Invalid mode '{mode}'. Expected 'fast' or 'full'.")

    _enforce_holdout_guard(
        tier,
        confirm_one_shot_holdout=confirm_one_shot_holdout,
        unlock_tier3=unlock_tier3,
    )

    if not isinstance(solver, AllostericSolver):
        raise TypeError("solver must implement evalpipe.contract.AllostericSolver")
    metadata = SolverMetadata.model_validate(solver.metadata)

    root = Path(base_dir).resolve() if base_dir is not None else _default_repo_root()
    manifest, manifest_sha, manifest_hashes = _load_and_verify_tier_manifest(root, tier)
    git_sha, git_dirty = _git_provenance(root)

    records: list[TargetEvalRecord] = []
    invariance_checks: list[dict[str, Any]] = []
    checked_monomer = False
    checked_oligomer = False
    checked_assembly = False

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

        # ZERO GROUND-TRUTH LEAKAGE: pass ONLY cleaned apo structure, graph, orthosteric_keys, seed.
        solver_out: SolverOutput | None = None
        err_msg: str | None = None
        fail_status: Literal["failed", "timeout"] = "failed"
        t0 = time.perf_counter()
        try:
            raw_out = _run_solver_with_timeout(
                solver,
                structure,
                graph,
                list(entry.orthosteric_residues),
                seed=seed,
                timeout_sec=timeout_sec,
            )
            solver_out = SolverOutput.model_validate(raw_out)
            if solver_out.runtime_sec == 0.0:
                solver_out = solver_out.model_copy(
                    update={"runtime_sec": max(0.0, time.perf_counter() - t0)}
                )
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            err_msg = f"Timeout ({timeout_sec:.1f}s): {exc}"
            fail_status = "timeout"
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            fail_status = "failed"

        rec = _evaluate_single_target(
            entry,
            structure,
            graph,
            solver_out,
            error_message=err_msg,
            failure_status=fail_status,
            mode=mode,
            seed=seed,
            base_dir=root,
            solver=solver,
            timeout_sec=timeout_sec,
        )
        records.append(rec)

        # Protocol v3.3 (F-RT-04, H-14): Verify SE(3)+permutation invariance on a monomer,
        # standard multi-chain oligomer, AND multi-char biological assembly (_asm1.cif) when present.
        if (
            verify_invariance
            and entry.stratum not in ("blind", "rigid_negative")
            and solver_out is not None
            and rec.status == "ok"
        ):
            is_assembly = ("_asm" in entry.apo_cif_path.lower()) or any(
                "-" in c for c in structure.chains
            )
            is_oligo = len(structure.chains) > 1
            should_check = (
                (not is_oligo and not checked_monomer)
                or (is_oligo and not is_assembly and not checked_oligomer)
                or (is_assembly and not checked_assembly)
            )
            if should_check:
                orig_scores, _ = _align_solver_output(structure, solver_out)
                chk = _run_se3_permutation_invariance_check(
                    solver,
                    structure,
                    graph,
                    entry,
                    orig_scores,
                    seed=seed,
                    n_rotations=2,
                    timeout_sec=timeout_sec,
                )
                invariance_checks.append(chk)
                if is_assembly:
                    checked_assembly = True
                elif is_oligo:
                    checked_oligomer = True
                else:
                    checked_monomer = True

    invariance_check: dict[str, Any] | None = None
    if invariance_checks:
        valid_drifts = [
            float(c["max_abs_score_drift"])
            for c in invariance_checks
            if c.get("max_abs_score_drift") is not None
        ]
        all_passed = all(bool(c.get("passed")) for c in invariance_checks)
        errors = [c["error"] for c in invariance_checks if c.get("error")]
        invariance_check = {
            "target_id": invariance_checks[0]["target_id"],
            "targets_checked": [c["target_id"] for c in invariance_checks],
            "per_target": invariance_checks,
            "max_abs_score_drift": max(valid_drifts) if valid_drifts else None,
            "passed": all_passed,
            "error": errors[0] if errors else None,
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
        manifest_sha256=manifest_sha,
        manifest_hashes=manifest_hashes,
        solver_spec=solver_spec,
        solver_sha256=solver_sha256,
        solver_metadata=metadata,
        n_targets_total=len(records),
        n_evaluated=sum(1 for r in records if r.status == "ok"),
        n_blind=sum(1 for r in records if r.status == "blind_predicted"),
        n_failed=sum(1 for r in records if r.status not in ("ok", "blind_predicted")),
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


def export_tier_inputs(
    tier: BenchmarkTier = "tier1_dev",
    output_dir: str | Path = Path("outputs/exported_inputs"),
    beta: float = 0.5,
    *,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
) -> Path:
    """Export ground-truth-FREE JSON input bundles for cross-environment/non-Python solvers.

    ZERO ``allosteric_residues`` or holo ground truth are exported.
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

        w_upper = np.triu(graph.weight_matrix, k=1)
        ei, ej = np.where(w_upper > 0.0)
        graph_edges = [
            [int(i), int(j), float(w_upper[i, j]), bool(graph.backbone_mask[i, j])]
            for i, j in zip(ei, ej, strict=True)
        ]

        payload: dict[str, Any] = {
            "harness_version": HARNESS_VERSION,
            "tier": tier,
            "manifest_sha256": manifest_sha,
            "beta": float(beta),
            "target_id": entry.target_id,
            "stratum": entry.stratum,
            "archetype": entry.archetype,
            "apo_pdb": entry.apo_pdb,
            "resolution_tier": structure.resolution_tier.value,
            "b_factor_valid": structure.b_factor_valid,
            "n_residues": len(structure.residues),
            "residue_keys": [r.key for r in structure.residues],
            "ca_coords": structure.ca_coords.tolist(),
            "rsasa": structure.rsasa_array.tolist(),
            "z_b": structure.z_b_array.tolist(),
            "orthosteric_keys": list(entry.orthosteric_residues),
            "graph_edges": graph_edges,
        }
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

    index_payload = {
        "harness_version": HARNESS_VERSION,
        "tier": tier,
        "manifest_sha256": manifest_sha,
        "beta": float(beta),
        "n_targets": len(index_targets),
        "targets": index_targets,
    }
    (tier_dir / "index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return tier_dir


def evaluate_predictions_file(
    predictions_path: str | Path,
    *,
    tier: BenchmarkTier = "tier1_dev",
    mode: Literal["fast", "full"] = "fast",
    beta: float = 0.5,
    seed: int = 42,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> EvaluationRunReport:
    """Evaluate a standardized predictions JSON file with exact parity to ``evaluate_solver``."""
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
        pred_path = root / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    raw_doc = json.loads(pred_path.read_text(encoding="utf-8"))
    if not isinstance(raw_doc, dict) or "metadata" not in raw_doc or "predictions" not in raw_doc:
        raise ValueError(
            "Predictions JSON must be an object containing 'metadata' and 'predictions' keys."
        )

    metadata = SolverMetadata.model_validate(raw_doc["metadata"])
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
        structure = load_and_clean_structure(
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
        if item is None:
            err_msg = f"Missing prediction for target_id '{entry.target_id}' (fixed full denominator)."
        else:
            try:
                solver_out = SolverOutput(
                    target_id=str(item["target_id"]),
                    residue_keys=item["residue_keys"],
                    residue_scores=item["residue_scores"],
                    connectivity_matrix=item.get("connectivity_matrix"),
                    metadata=metadata,
                    runtime_sec=float(item.get("runtime_sec", 0.0)),
                )
            except Exception as exc:
                err_msg = f"Invalid prediction payload for '{entry.target_id}': {exc}"

        rec = _evaluate_single_target(
            entry,
            structure,
            graph,
            solver_out,
            error_message=err_msg,
            mode=mode,
            seed=seed,
            base_dir=root,
            solver=None,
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
        n_failed=sum(1 for r in records if r.status not in ("ok", "blind_predicted")),
        invariance_check=None,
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


def _canonical_pseudo_orthosteric_patch(
    structure: CleanedStructure,
    *,
    patch_size: int = 12,
    contact_cutoff_A: float = 8.0,
) -> list[str]:
    """Build a deterministic canonical contiguous BFS surface patch for pseudo-seed diagnostics (H-02).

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
    adj, sub_dmat = _build_surface_adjacency(surf_arr, structure.ca_dmat, contact_cutoff_A=contact_cutoff_A)
    local_patch = _grow_bfs_patch_deterministic(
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


def _compute_within_protein_spatial_null_z(
    structure: CleanedStructure,
    aligned_scores: np.ndarray,
    ortho_keys: list[str],
    *,
    seed: int,
    target_id: str,
    n_permutations: int = 50,
) -> tuple[float, float, float, float, int, list[Any]]:
    """Compute observed Top-1 site score and Within-Protein Spatial Null-Z (H-02).

    Permutes ``aligned_scores`` across distal residues ``R = n_permutations`` times
    deterministically (seeded by ``(seed, target_id)``), projects each permutation
    through ``project_cleaned_structure`` on the identical protein structure, and
    returns ``(top1_obs, z_spatial, perm_mean, perm_sd, n_surf_eligible, obs_sites)``.
    """
    proj_obs = project_cleaned_structure(structure, aligned_scores, ortho_keys=ortho_keys)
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
        proj_r = project_cleaned_structure(structure, s_perm, ortho_keys=ortho_keys)
        s_top1 = float(proj_r.sites[0].score) if proj_r.sites else 0.0
        perm_top1[r] = s_top1 if math.isfinite(s_top1) else 0.0

    perm_mean = float(np.mean(perm_top1))
    perm_sd = float(np.std(perm_top1, ddof=1)) if n_perm > 1 else 0.0
    diff = top1_obs - perm_mean
    if perm_sd > 1e-12:
        z_spatial = float(diff / perm_sd)
    elif abs(diff) > 1e-12:
        # Monotone finite-sample boundary cap when all R permutations collapse to a constant
        # (e.g., R/R zero-cluster permutations on a large protein with a compact sparse pocket),
        # preventing a cliff drop from +sqrt(R) (at R-1 zeros) down to 0.0 (at R zeros).
        z_spatial = float(math.copysign(math.sqrt(float(n_perm)), diff))
    else:
        z_spatial = 0.0
    if not math.isfinite(z_spatial):
        z_spatial = 0.0
    return top1_obs, z_spatial, perm_mean, perm_sd, n_surf, proj_obs.sites


def _compute_specificity_summary(
    pos_records: list[SpecificityTargetRecord],
    neg_records: list[SpecificityTargetRecord],
) -> dict[str, Any]:
    """Compute uniform fixed-denominator specificity metrics across positive and negative cohorts (H-02)."""
    if not pos_records or not neg_records:
        return {
            "z_spatial_sep_auroc": None,
            "size_residualized_sep_auroc": None,
            "raw_top1_sep_auroc_confounded_diagnostic": None,
            "adaptive_z_threshold": None,
            "adaptive_threshold_source": None,
            "adaptive_far": None,
            "n_false_alarms": None,
            "size_ols_slope_log_nsurf": None,
            "size_ols_r_squared": None,
        }

    all_recs = pos_records + neg_records
    labels = np.asarray([1] * len(pos_records) + [0] * len(neg_records), dtype=np.int8)
    z_all = np.asarray([float(r.z_spatial) for r in all_recs], dtype=np.float64)
    raw_all = np.asarray([float(r.top1_score) for r in all_recs], dtype=np.float64)
    log_nsurf = np.log(
        np.maximum(np.asarray([float(r.n_surface_eligible) for r in all_recs], dtype=np.float64), 2.0)
    )

    z_sep_auroc = compute_auroc(z_all, labels)
    raw_sep_auroc = compute_auroc(raw_all, labels)

    # log(N_surf)-residualized SepAUROC via OLS: Top1_score ~ 1 + log(N_surf)
    x_mat = np.column_stack([np.ones(len(all_recs), dtype=np.float64), log_nsurf])
    beta_ols, _, _, _ = np.linalg.lstsq(x_mat, raw_all, rcond=None)
    slope = float(beta_ols[1]) if math.isfinite(float(beta_ols[1])) else 0.0
    y_hat = x_mat @ beta_ols
    residuals = raw_all - y_hat
    rss = float(np.sum(residuals**2))
    tss = float(np.sum((raw_all - float(np.mean(raw_all))) ** 2))
    r_squared = float(np.clip(1.0 - rss / tss, 0.0, 1.0)) if tss > 1e-15 else 0.0
    size_resid_auroc = compute_auroc(residuals, labels)

    # Uniform adaptive FAR calibrated on Z_spatial using consistent top5_hit (JI >= 0.25).
    pos_hit_z = [float(r.z_spatial) for r in pos_records if r.top5_hit is True]
    if pos_hit_z:
        adaptive_thr = float(np.median(pos_hit_z))
        thr_source = "positive_median_top5_hit_z_spatial"
    else:
        adaptive_thr = float(np.median([float(r.z_spatial) for r in pos_records]))
        thr_source = "positive_median_all_z_spatial_fallback"

    n_false_alarms = sum(1 for r in neg_records if float(r.z_spatial) > adaptive_thr)
    adaptive_far = float(n_false_alarms) / float(len(neg_records))

    return {
        "z_spatial_sep_auroc": float(z_sep_auroc),
        "size_residualized_sep_auroc": float(size_resid_auroc),
        "raw_top1_sep_auroc_confounded_diagnostic": float(raw_sep_auroc),
        "adaptive_z_threshold": adaptive_thr,
        "adaptive_threshold_source": thr_source,
        "adaptive_far": adaptive_far,
        "n_false_alarms": int(n_false_alarms),
        "size_ols_slope_log_nsurf": slope,
        "size_ols_r_squared": r_squared,
    }


def evaluate_specificity(
    solver: AllostericSolver,
    *,
    positive_tier: BenchmarkTier = "tier1_dev",
    negative_tier: BenchmarkTier = "aux_rigid_negatives",
    beta: float = 0.5,
    seed: int = 42,
    timeout_sec: float = 900.0,
    n_spatial_permutations: int = 50,
    pseudo_patch_size: int = 12,
    confirm_one_shot_holdout: bool = False,
    unlock_tier3: bool = False,
    base_dir: str | Path | None = None,
    solver_spec: str = "",
    solver_sha256: str = "",
    output_path: str | Path | None = None,
) -> SpecificityReport:
    """Evaluate size-invariant, seed-honest specificity on ``tier1_dev`` + ``aux_rigid_negatives`` (Protocol v3.3, H-02).

    - **Unseeded solvers (``uses_orthosteric_seed=False``):** Evaluates all targets under
      uniform fixed denominators, computing Within-Protein Spatial Null-Z (``Z_spatial``
      over ``R=50`` deterministic spatial score permutations), ``log(N_surf)``-residualized
      SepAUROC, and uniform adaptive FAR.
    - **Seeded solvers (``uses_orthosteric_seed=True``):** NEVER invokes ``solver.solve``
      with empty ``orthosteric_keys = []``! Main specificity status is
      ``"not_applicable_seed_required"`` (N/A), alongside a clearly separated secondary
      ``pseudo_seed_diagnostic`` using a deterministic canonical 12-residue contiguous BFS
      surface patch on each rigid negative.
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
    ) -> SpecificityTargetRecord:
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
        ortho_keys = (
            list(ortho_override)
            if ortho_override is not None
            else list(entry.orthosteric_residues)
        )
        ortho_idx = [structure.key_to_idx[k] for k in ortho_keys if k in structure.key_to_idx]
        distal_mask_arr, _, eligible_mask_arr = build_surface_and_distal_mask(
            structure.ca_coords,
            structure.heavy_atoms_by_idx,
            structure.rsasa_array,
            structure.ca_neighbors_10a_array,
            ortho_idx,
        )
        n_surf_default = int(np.sum(eligible_mask_arr))

        err_msg: str | None = None
        fail_status: Literal["failed", "timeout", "failed_degenerate"] = "failed"
        aligned_scores: np.ndarray | None = None
        try:
            raw_out = _run_solver_with_timeout(
                solver,
                structure,
                graph,
                ortho_keys,
                seed=seed,
                timeout_sec=timeout_sec,
            )
            validated = SolverOutput.model_validate(raw_out)
            aligned_scores, _ = _align_solver_output(structure, validated)
            d_scores = aligned_scores[distal_mask_arr]
            if (
                d_scores.size == 0
                or not bool(np.all(np.isfinite(d_scores)))
                or float(np.ptp(d_scores)) <= 1e-12
            ):
                err_msg = "Degenerate distal score vector (non-finite or distal ptp <= 1e-12)."
                fail_status = "failed_degenerate"
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            err_msg = f"Timeout ({timeout_sec:.1f}s): {exc}"
            fail_status = "timeout"
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            fail_status = "failed"

        if err_msg is not None or aligned_scores is None:
            return SpecificityTargetRecord(
                target_id=entry.target_id,
                cohort=cohort,
                tier=entry.tier,
                n_residues=len(structure.residues),
                n_surface_eligible=n_surf_default,
                status=fail_status,
                error_message=err_msg,
                top1_score=0.0,
                z_spatial=0.0,
                perm_mean=0.0,
                perm_sd=0.0,
                n_spatial_permutations=int(n_spatial_permutations),
                top5_hit=False if cohort == "positive" else None,
                pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
            )

        top1_obs, z_sp, perm_mean, perm_sd, n_surf, obs_sites = (
            _compute_within_protein_spatial_null_z(
                structure,
                aligned_scores,
                ortho_keys,
                seed=seed,
                target_id=entry.target_id,
                n_permutations=n_spatial_permutations,
            )
        )
        top5_hit_val: bool | None = None
        if cohort == "positive":
            allo_keys = entry.allosteric_residues_distal or entry.allosteric_residues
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
            top1_score=top1_obs,
            z_spatial=z_sp,
            perm_mean=perm_mean,
            perm_sd=perm_sd,
            n_spatial_permutations=int(n_spatial_permutations),
            top5_hit=top5_hit_val,
            pseudo_orthosteric_keys=list(ortho_override) if ortho_override else [],
        )

    # Evaluate positive cohort (all non-blind entries under fixed denominator).
    pos_entries = [
        e
        for e in pos_manifest.entries
        if e.stratum not in ("blind", "rigid_negative") and len(e.allosteric_residues) > 0
    ]
    pos_records = [_eval_cohort_entry(e, "positive") for e in pos_entries]
    n_pos_failed = sum(1 for r in pos_records if r.status != "ok")

    if metadata.uses_orthosteric_seed:
        # H-02 Seed-Honest Protocol: NEVER pass empty orthosteric_keys=[] to seeded solvers.
        pseudo_neg_records: list[SpecificityTargetRecord] = []
        for entry in neg_manifest.entries:
            cif_path = root / entry.apo_cif_path
            min_seq, max_seq = _entry_seq_bounds(entry)
            struct_tmp = load_and_clean_structure(
                cif_path,
                chains=entry.apo_chains,
                min_seq=min_seq,
                max_seq=max_seq,
                fallback_resolution_A=entry.apo_resolution_A,
            )
            pseudo_keys = _canonical_pseudo_orthosteric_patch(
                struct_tmp, patch_size=pseudo_patch_size
            )
            pseudo_neg_records.append(
                _eval_cohort_entry(entry, "rigid_negative", ortho_override=pseudo_keys)
            )

        pseudo_metrics = _compute_specificity_summary(pos_records, pseudo_neg_records)
        pseudo_diag: dict[str, Any] = {
            "protocol_role": "secondary_pseudo_seed_diagnostic",
            "pseudo_patch_size": int(pseudo_patch_size),
            "n_negative_total": len(pseudo_neg_records),
            "n_negative_failed": sum(1 for r in pseudo_neg_records if r.status != "ok"),
            **pseudo_metrics,
            "negative_records": [r.model_dump() for r in pseudo_neg_records],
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
        neg_records = [_eval_cohort_entry(e, "rigid_negative", ortho_override=[]) for e in neg_manifest.entries]
        n_neg_failed = sum(1 for r in neg_records if r.status != "ok")
        metrics = _compute_specificity_summary(pos_records, neg_records)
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
            n_spatial_permutations=int(n_spatial_permutations),
            solver_spec=solver_spec,
            solver_sha256=solver_sha256,
            solver_metadata=metadata,
            status="ok",
            reason=None,
            n_positive_total=len(pos_records),
            n_positive_failed=n_pos_failed,
            n_negative_total=len(neg_records),
            n_negative_failed=n_neg_failed,
            positive_records=pos_records,
            negative_records=neg_records,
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


def scaffold_solver(
    name: str,
    *,
    track: Literal["A", "B"] = "A",
    output_dir: str | Path = Path("submissions"),
) -> tuple[Path, Path]:
    """Generate a ruff-clean starter solver and unit test under ``<output_dir>/<name>/``."""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9_-]*$", name):
        raise ValueError(
            f"Invalid solver name '{name}'. Use letters, digits, '_' or '-', starting with a letter."
        )
    if track not in ("A", "B"):
        raise ValueError(f"Invalid track '{track}'. Expected 'A' or 'B'.")

    parts = [p for p in re.split(r"[_-]+", name) if p]
    class_name = "".join(p[:1].upper() + p[1:] for p in parts) + "Solver"
    uses_custom_graph = track == "B"

    target_dir = Path(output_dir) / name
    target_dir.mkdir(parents=True, exist_ok=True)
    solver_path = target_dir / "solver.py"
    test_path = target_dir / "test_solver.py"

    solver_code = f'''"""Starter Track {track} allosteric solver scaffolded by ``evalpipe init-solver``."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle


class {class_name}:
    """Starter Track {track} solver for ``{name}``."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="{name}",
            family="custom",
            paradigm="classical_physics",
            track="{track}",
            uses_orthosteric_seed=False,
            uses_custom_graph={uses_custom_graph},
            uses_external_ml=False,
            hyperparameters={{}},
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
        """Compute per-residue allosteric scores (replace with your method)."""
        t0 = time.perf_counter()
        keys = [r.key for r in structure.residues]
        # Weighted degree centrality on the canonical GraphBundle as a placeholder.
        weights = np.asarray(graph.weight_matrix, dtype=np.float64)
        scores = np.sum(weights, axis=1)
        elapsed = max(0.0, time.perf_counter() - t0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(x) for x in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=elapsed,
        )
'''

    test_code = f'''"""Structure-free contract unit test for ``{name}``."""

from __future__ import annotations

import math

import numpy as np

from evalpipe.contract import AllostericSolver
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResidueInfo, ResolutionTier
from evalpipe.runner import load_solver


def _make_synthetic_inputs() -> tuple[CleanedStructure, GraphBundle]:
    coords = np.array(
        [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0], [11.4, 0.0, 0.0]],
        dtype=np.float64,
    )
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues = [
        ResidueInfo(
            key=f"A:{{i + 1}}",
            chain="A",
            auth_seq_id=i + 1,
            comp="ALA",
            ca_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            cb_or_centroid_xyz=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=2,
        )
        for i in range(4)
    ]
    struct = CleanedStructure(
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic test protein",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={{}},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=np.full(4, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(4, 2.0, dtype=np.float64),
        z_b_array=np.zeros(4, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={{r.key: idx for idx, r in enumerate(residues)}},
        heavy_atoms_by_idx=[[("CA", "C", coords[i])] for i in range(4)],
    )
    w = np.array(
        [
            [0.0, 1.0, 0.2, 0.0],
            [1.0, 0.0, 1.0, 0.2],
            [0.2, 1.0, 0.0, 1.0],
            [0.0, 0.2, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    bb = np.array(
        [
            [False, True, False, False],
            [True, False, True, False],
            [False, True, False, True],
            [False, False, True, False],
        ],
        dtype=bool,
    )
    graph = GraphBundle(
        resolution_tier=ResolutionTier.R1,
        n_residues=4,
        beta=0.5,
        backbone_mask=bb,
        noncovalent_mask=(w > 0) & (~bb),
        eps_matrix=w.copy(),
        weight_matrix=w,
        heavy_atom_edge_count=2,
        edge_class_counts={{"backbone": 3, "noncovalent": 2}},
    )
    return struct, graph


def test_scaffolded_solver_contract() -> None:
    solver, _ = load_solver("{solver_path.as_posix()}:{class_name}")
    assert isinstance(solver, AllostericSolver)
    struct, graph = _make_synthetic_inputs()
    out1 = solver.solve(struct, graph, ["A:1"], seed=42)
    out2 = solver.solve(struct, graph, ["A:1"], seed=42)
    assert out1.residue_keys == [r.key for r in struct.residues]
    assert all(math.isfinite(s) for s in out1.residue_scores)
    assert out1.residue_scores == out2.residue_scores
'''

    solver_path.write_text(solver_code, encoding="utf-8")
    test_path.write_text(test_code, encoding="utf-8")
    return solver_path, test_path
