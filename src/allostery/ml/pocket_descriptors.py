"""Traditional ML Pocket-Descriptor Allosteric & Binding-Site Solvers.

Implements three pure Traditional ML baselines (``track="B"``, ``paradigm="ml_dl"``,
``taxonomy_group="traditional_ml"``) trained on handcrafted geometric/physicochemical
pocket or surface descriptors, with lazy ``.tools/`` resolution so this module imports
cleanly in offline CI:

- ``FPocketPocketScoreSolver`` (``fpocket``, Le Guilloux et al. 2009):
  FPocket 4.x supervised Partial Least Squares (PLS) regression score
  (``HEADER 0 - Pocket Score``).
- ``FPocketDrugScoreSolver`` (``fpocket_drug_score``, Schmidtke & Barril 2010):
  FPocket 4.x 5-descriptor logistic/GLM druggability score
  (``HEADER 1 - Drug Score``).
- ``P2RankSolver`` (``p2rank``, Krivak & Hoksza 2018):
  P2Rank 2.5.1 default zero-MSA Random Forest ligandability predictor
  (per-residue ``probability`` from ``*_residues.csv``).
"""

from __future__ import annotations

import csv
import math
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from allostery._learned_shared import (
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    get_leakage_clean_targets,
    get_model_checkpoint_sha256,
    ml_cache_env,
    ml_tool_path,
    resolve_solver_timeout_sec,
    resolve_tool,
    write_cleaned_pdb,
)
from allostery.interface import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

_FPOCKET_SCORE_RE = re.compile(r"HEADER\s+0\s+-\s+Pocket\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?)")
_FPOCKET_DRUG_RE = re.compile(r"HEADER\s+1\s+-\s+Drug\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?)")
_RNUM_ICODE_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")


def parse_fpocket_pocket_scores(
    out_dir: Path,
    residue_map: Sequence[dict[str, Any]],
    n_residues: int,
) -> tuple[np.ndarray, int]:
    """Parse ``HEADER 0 - Pocket Score`` (Le Guilloux 2009 PLS) from fpocket 4.x output.

    Negative-PLS sentinel convention: FPocket 4.x ``HEADER 0`` linear PLS pocket scores
    can be negative. When any detected pocket has ``p_score <= 0.0``, non-pocket
    background residues are assigned ``min(pocket_scores) - 1.0`` (strictly below every
    detected cavity, preserving the full monotone pocket ranking without clipping negative
    pockets into the background); when all detected pockets are strictly positive,
    non-pocket background remains ``0.0``.
    """
    pockets_dir = out_dir / "pockets"
    if not pockets_dir.exists():
        return np.zeros(n_residues, dtype=np.float64), 0

    lookup = build_pdb_residue_lookup(residue_map)
    pocket_files = sorted(pockets_dir.glob("pocket*_atm.pdb"))
    parsed_pockets: list[tuple[float, set[int]]] = []
    for pfile in pocket_files:
        text = pfile.read_text(encoding="utf-8", errors="ignore")
        m = _FPOCKET_SCORE_RE.search(text)
        if m is None:
            continue
        p_score = float(m.group(1))
        if not math.isfinite(p_score):
            continue
        seen_indices: set[int] = set()
        for line in text.splitlines():
            if not line.startswith("ATOM  ") or len(line) < 27:
                continue
            ch = line[21].strip()
            rnum_s = line[22:26].strip()
            ic = line[26].strip()
            try:
                rn = int(rnum_s)
            except ValueError:
                continue
            orig_idx = lookup.get((ch, rn, ic))
            if orig_idx is None:
                orig_idx = lookup.get((ch, rn, ""))
            if orig_idx is not None:
                seen_indices.add(orig_idx)
        parsed_pockets.append((p_score, seen_indices))

    n_pockets = len(parsed_pockets)
    if n_pockets == 0:
        return np.zeros(n_residues, dtype=np.float64), 0

    min_pocket_score = min(ps for ps, _ in parsed_pockets)
    background_sentinel = (min_pocket_score - 1.0) if min_pocket_score <= 0.0 else 0.0
    scores = np.full(n_residues, background_sentinel, dtype=np.float64)
    has_pocket = np.zeros(n_residues, dtype=bool)
    for p_score, seen_indices in parsed_pockets:
        for orig_idx in seen_indices:
            if not has_pocket[orig_idx] or p_score > scores[orig_idx]:
                scores[orig_idx] = p_score
                has_pocket[orig_idx] = True
    return scores, n_pockets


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
            row = {
                k.strip(): (v.strip() if v is not None else "")
                for k, v in raw_row.items()
                if k is not None
            }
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


class FPocketPocketScoreSolver:
    """Traditional ML: FPocket 4.x supervised PLS Pocket Score (Le Guilloux et al. 2009).

    ``HEADER 0 - Pocket Score`` is a supervised Partial Least Squares (PLS)
    regression trained on holo ligand-binding pockets.
    """

    def __init__(
        self,
        *,
        fpocket_bin: Path | None = None,
        timeout_sec: float | None = None,
        canonicalize: bool = True,
    ) -> None:
        self._fpocket_bin = fpocket_bin
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self._canonicalize = bool(canonicalize)
        self.metadata = SolverMetadata(
            solver_name="fpocket",
            family="pocket_descriptors",
            paradigm="ml_dl",
            taxonomy_group="traditional_ml",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="LeGuilloux2009_PLS_LigandPockets",
            leakage_clean_targets=get_leakage_clean_targets("fpocket"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=0.1294,
            hyperparameters={
                "tool": "fpocket",
                "score_field": "HEADER 0 - Pocket Score (Le Guilloux et al. 2009 supervised PLS)",
                "score_aggregation": "max_pocket_score",
                "leakage_audit_note": "UNDISCLOSED_SPLIT: uses transparent temporal post-2010 deposition proxy (11/25 v1.2 tier1_dev targets whose apo & holo PDBs were deposited > 2010-12-31).",
                "canonicalized_for_se3": self._canonicalize,
                "checkpoint_sha256": get_model_checkpoint_sha256("fpocket_drug_score"),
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
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "FPocketPocketScoreSolver requires heavy-atom coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")

        with tempfile.TemporaryDirectory(prefix="fpocket_pls_") as tmpdir:
            pdb_path = Path(tmpdir) / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            residue_map = write_cleaned_pdb(work_struct, pdb_path)
            proc = subprocess.run(
                [str(exe), "-f", str(pdb_path)],
                cwd=tmpdir,
                env=ml_cache_env(),
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"fpocket exited with status {proc.returncode} on {pdb_path.name}: "
                    f"{(proc.stderr or proc.stdout).strip()[:400]}"
                )
            out_dir = Path(tmpdir) / f"{pdb_path.stem}_out"
            pocket_scores, _ = parse_fpocket_pocket_scores(out_dir, residue_map, n)

        final_scores = np.where(np.isfinite(pocket_scores), pocket_scores, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in final_scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


class FPocketDrugScoreSolver:
    """Traditional ML: FPocket 4.x learned druggability GLM/logistic score (Schmidtke & Barril 2010)."""

    def __init__(
        self,
        *,
        fpocket_bin: Path | None = None,
        timeout_sec: float | None = None,
        canonicalize: bool = True,
    ) -> None:
        self._fpocket_bin = fpocket_bin
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self._canonicalize = bool(canonicalize)
        self.metadata = SolverMetadata(
            solver_name="fpocket_drug_score",
            family="pocket_descriptors",
            paradigm="ml_dl",
            taxonomy_group="traditional_ml",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_DCD_NRDD_GLM",
            leakage_clean_targets=get_leakage_clean_targets("fpocket_drug_score"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=0.1294,
            hyperparameters={
                "tool": "fpocket",
                "score_field": "HEADER 1 - Drug Score (Schmidtke & Barril 2010 GLM/logistic druggability)",
                "score_aggregation": "max_druggability_score",
                "leakage_audit_note": "UNDISCLOSED_SPLIT: uses transparent temporal post-2010 deposition proxy (11/25 v1.2 tier1_dev targets whose apo & holo PDBs were deposited > 2010-12-31).",
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": {"1BTL": 0.1294, "3CHY": 0.0236},
                "checkpoint_sha256": get_model_checkpoint_sha256("fpocket_drug_score"),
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
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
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
    """Traditional ML: P2Rank 2.5.1 default zero-MSA Random Forest ligandability predictor (Krivak & Hoksza 2018)."""

    def __init__(
        self,
        *,
        prank_bin: Path | None = None,
        java_home: Path | None = None,
        timeout_sec: float | None = None,
        canonicalize: bool = True,
    ) -> None:
        self._prank_bin = prank_bin
        self._java_home = java_home
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self._canonicalize = bool(canonicalize)
        self.metadata = SolverMetadata(
            solver_name="p2rank",
            family="pocket_descriptors",
            paradigm="ml_dl",
            taxonomy_group="traditional_ml",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=True,
            training_source="Crystal_Holo_CHEN11",
            leakage_clean_targets=get_leakage_clean_targets("p2rank"),
            r3_policy="unsupported",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=0.4106,
            hyperparameters={
                "tool": "p2rank_2.5.1",
                "model": "default_zero_msa",
                "score_column": "probability",
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift": {"1BTL": 0.4106, "3CHY": 0.2405},
                "checkpoint_sha256": get_model_checkpoint_sha256("p2rank"),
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
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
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


__all__ = [
    "FPocketDrugScoreSolver",
    "FPocketPocketScoreSolver",
    "P2RankSolver",
    "parse_fpocket_drug_scores",
    "parse_fpocket_pocket_scores",
    "parse_p2rank_residues_csv",
]
