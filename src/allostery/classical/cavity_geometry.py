"""Classical Cavity Geometry and Affinity-Grid Pocket Solvers.

Every external binary and isolated biophysical Python interpreter is resolved
and invoked lazily via ``subprocess`` so this module imports cleanly in CI with
only base dependencies (NumPy, SciPy, Pydantic, ``evalpipe``).

Implements:
- ``FPocketVolumeSolver`` (``fpocket_volume``, Le Guilloux et al. 2009): pure
  unsupervised Voronoi alpha-sphere convex-hull cavity volume (zero trained ML weights).
- ``GHECOMSolver`` (``ghecom``, Kawabata 2010): multiscale mathematical-morphology pocketness.
- ``PyKVFinderSolver`` (``pykvfinder``, Guerra et al. 2021): dual-probe 3D grid cavity volume.
- ``AutoSiteSolver`` (``autosite``, Ravindranath & Sanner 2016): physical AutoDock4
  affinity-grid probes scored by official ``v * buriedness^2 / Rg``.
"""

from __future__ import annotations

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

from allostery.classical._shared import (
    adfr_tool_path,
    biophys_python_path,
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    resolve_solver_timeout_sec,
    resolve_tool,
    write_cleaned_pdb,
)
from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

_FPOCKET_SCORE_RE = re.compile(r"HEADER\s+0\s+-\s+Pocket\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?)")
_FPOCKET_DRUG_RE = re.compile(r"HEADER\s+1\s+-\s+Drug\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?)")
_FPOCKET_CONVEX_VOL_RE = re.compile(
    r"HEADER\s+10\s+-\s+Pocket\s+volume\s*\(convex\s+hull\)\s*:\s*([+-]?\d+(?:\.\d+)?)"
)
_FPOCKET_ALPHA_COUNT_RE = re.compile(
    r"HEADER\s+2\s+-\s+Number\s+of\s+alpha\s+spheres\s*:\s*([+-]?\d+(?:\.\d+)?)"
)
_RNUM_ICODE_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")


def parse_fpocket_output_dir(
    out_dir: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse FPocket ``*_out/pockets/pocket*_atm.pdb`` files into per-residue druggability and pocket scores.

    Returns ``(drug_scores, pocket_scores, n_pockets)`` aligned to original ``structure.residues`` indices.
    """
    drug_scores = np.zeros(n_residues, dtype=np.float64)
    pocket_scores = np.zeros(n_residues, dtype=np.float64)
    pockets_dir = out_dir / "pockets"
    if not pockets_dir.exists():
        return drug_scores, pocket_scores, 0

    lookup = build_pdb_residue_lookup(residue_map)
    pocket_files = sorted(pockets_dir.glob("pocket*_atm.pdb"))
    n_pockets = 0

    for pfile in pocket_files:
        text = pfile.read_text(encoding="utf-8", errors="ignore")
        drug_match = _FPOCKET_DRUG_RE.search(text)
        score_match = _FPOCKET_SCORE_RE.search(text)
        drug_val = float(drug_match.group(1)) if drug_match else 0.0
        score_val = float(score_match.group(1)) if score_match else 0.0
        if not math.isfinite(drug_val):
            drug_val = 0.0
        if not math.isfinite(score_val):
            score_val = 0.0
        drug_val = max(0.0, drug_val)
        score_val = max(0.0, score_val)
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
            if score_val > pocket_scores[idx]:
                pocket_scores[idx] = score_val

    return drug_scores, pocket_scores, n_pockets


def run_fpocket_on_pdb(
    pdb_path: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
    *,
    fpocket_bin: Path | None = None,
    timeout_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run MIT ``fpocket`` with default parameters on ``pdb_path`` and parse residue scores."""
    exe = fpocket_bin if fpocket_bin is not None else resolve_tool("fpocket")
    proc = subprocess.run(
        [str(exe), "-f", str(pdb_path)],
        cwd=str(pdb_path.parent),
        capture_output=True,
        text=True,
        timeout=resolve_solver_timeout_sec(timeout_sec),
        start_new_session=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"fpocket exited with status {proc.returncode} on {pdb_path.name}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    out_dir = pdb_path.parent / f"{pdb_path.stem}_out"
    return parse_fpocket_output_dir(out_dir, residue_map, n_residues)


def parse_ghecom_res_file(
    res_path: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Parse GHECOM ``-ores`` residue-based multiscale pocketness file.

    Extracts Column 8 (``pocketness``, higher = deeper pocket) and aligns
    bijectively to original ``structure.residues`` indices.
    """
    scores = np.zeros(n_residues, dtype=np.float64)
    if not res_path.exists():
        return scores

    lookup = build_pdb_residue_lookup(residue_map)
    for line in res_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 8:
            continue
        m = _RNUM_ICODE_RE.match(parts[0])
        if m is None:
            continue
        resseq = int(m.group(1))
        icode = m.group(2)
        chain = parts[1].strip()
        try:
            pocketness = float(parts[7])
        except ValueError:
            continue
        if not math.isfinite(pocketness):
            continue
        orig_idx = lookup.get((chain, resseq, icode))
        if orig_idx is None:
            orig_idx = lookup.get((chain, resseq, ""))
        if orig_idx is not None:
            scores[orig_idx] = max(0.0, pocketness)

    return scores


def parse_fpocket_volume_dir(
    out_dir: Path,
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> tuple[np.ndarray, int]:
    """Parse FPocket ``*_out/pockets/pocket*_atm.pdb`` pure geometric convex-hull volume.

    Extracts ``HEADER 10 - Pocket volume (convex hull)`` (deterministic pure Voronoi
    alpha-sphere convex-hull volume in A^3, zero trained ML weights and zero MC jitter;
    falls back to ``HEADER 2 - Number of alpha spheres`` if convex-hull volume is absent)
    and assigns each residue the maximum volume among pockets it lines.
    """
    vol_scores = np.zeros(n_residues, dtype=np.float64)
    pockets_dir = out_dir / "pockets"
    if not pockets_dir.exists():
        return vol_scores, 0

    lookup = build_pdb_residue_lookup(residue_map)
    pocket_files = sorted(pockets_dir.glob("pocket*_atm.pdb"))
    n_pockets = 0

    for pfile in pocket_files:
        text = pfile.read_text(encoding="utf-8", errors="ignore")
        vol_match = _FPOCKET_CONVEX_VOL_RE.search(text)
        if vol_match:
            vol_val = float(vol_match.group(1))
        else:
            cnt_match = _FPOCKET_ALPHA_COUNT_RE.search(text)
            vol_val = float(cnt_match.group(1)) if cnt_match else 0.0
        if not math.isfinite(vol_val):
            vol_val = 0.0
        vol_val = max(0.0, vol_val)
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
            if vol_val > vol_scores[idx]:
                vol_scores[idx] = vol_val

    return vol_scores, n_pockets


class FPocketVolumeSolver:
    """Pure zero-ML Voronoi alpha-sphere convex-hull pocket volume (Le Guilloux et al. 2009).

    Serves as the Track B pure-classical geometric anchor (distinct from the supervised
    PLS Pocket Score in ``allostery.ml.pocket_descriptors``).
    """

    def __init__(
        self,
        *,
        fpocket_bin: Path | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._fpocket_bin = fpocket_bin
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="fpocket_volume",
            family="geometry_pockets",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "fpocket",
                "min_alpha_size_A": 3.4,
                "max_alpha_size_A": 6.2,
                "clustering_distance_A": 2.4,
                "score_field": "HEADER 10 - Pocket volume (convex hull) [pure zero-ML Voronoi geometry]",
                "score_aggregation": "max_pocket_convex_hull_volume",
                "uses_force_field": False,
                "emits_connectivity_matrix": False,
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "FPocketVolumeSolver requires heavy-atom coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        canon = canonicalize_se3_structure(structure)
        exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")
        with tempfile.TemporaryDirectory(prefix="fpocket_vol_") as tmpdir:
            pdb_path = Path(tmpdir) / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            residue_map = write_cleaned_pdb(canon, pdb_path)
            proc = subprocess.run(
                [str(exe), "-f", str(pdb_path)],
                cwd=str(pdb_path.parent),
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
            out_dir = pdb_path.parent / f"{pdb_path.stem}_out"
            vol_scores, _ = parse_fpocket_volume_dir(out_dir, residue_map, n)

        final_scores = np.where(np.isfinite(vol_scores), vol_scores, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in final_scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


class GHECOMSolver:
    """CB4 Secondary #12: GHECOM multiscale mathematical-morphology pocketness (Kawabata 2010)."""

    def __init__(
        self,
        *,
        ghecom_bin: Path | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._ghecom_bin = ghecom_bin
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="ghecom",
            family="geometry_pockets",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "ghecom",
                "mode": "M",
                "mode_note": "Multiscale mathematical-morphology pocket mode (-M M) emitting continuous per-residue pocketness (Kawabata 2010)",
                "grid_width_A": 0.8,
                "r_small_A": 1.87,
                "r_large_min_A": 2.0,
                "r_large_max_A": 10.0,
                "r_large_bin_A": 0.5,
                "uses_force_field": False,
                "emits_connectivity_matrix": False,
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
                "GHECOMSolver requires heavy-atom coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        canon = canonicalize_se3_structure(structure)
        exe = self._ghecom_bin if self._ghecom_bin is not None else resolve_tool("ghecom")

        with tempfile.TemporaryDirectory(prefix="ghecom_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            res_out = tmp / "ghecom_res.txt"
            residue_map = write_cleaned_pdb(canon, pdb_path)
            proc = subprocess.run(
                [str(exe), "-M", "M", "-ipdb", pdb_path.name, "-ores", res_out.name],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
                check=False,
            )
            if not res_out.exists() or res_out.stat().st_size == 0:
                raise RuntimeError(
                    f"ghecom failed to produce residue pocketness output (exit {proc.returncode}) "
                    f"on {pdb_path.name}: {(proc.stderr or proc.stdout).strip()[:400]}"
                )
            scores = parse_ghecom_res_file(res_out, residue_map, n)

        scores = np.where(np.isfinite(scores), scores, 0.0)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )



def parse_pykvfinder_output_json(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Parse pyKVFinder cavity volume JSON into per-residue cavity scores (Guerra et al. 2021)."""
    scores = np.zeros(n_residues, dtype=np.float64)
    cav_residues: dict[str, list[list[str]]] = payload.get("residues", {}) or {}
    volume: dict[str, float] = payload.get("volume", {}) or {}
    if not cav_residues:
        return scores

    lookup = build_pdb_residue_lookup(residue_map)
    for cav_id, res_list in cav_residues.items():
        vol = float(volume.get(cav_id, 0.0) or 0.0)
        if not math.isfinite(vol) or vol <= 0.0:
            continue
        # Official Guerra et al. (2021) pyKVFinder cavity ranking by volume (A^3)
        cav_score = vol

        for entry in res_list:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            res_str = str(entry[0]).strip()
            chain = str(entry[1]).strip()
            m = _RNUM_ICODE_RE.match(res_str)
            if m is None:
                continue
            resseq = int(m.group(1))
            icode = m.group(2)
            orig_idx = lookup.get((chain, resseq, icode))
            if orig_idx is None:
                orig_idx = lookup.get((chain, resseq, ""))
            if orig_idx is not None and cav_score > scores[orig_idx]:
                scores[orig_idx] = cav_score

    return np.where(np.isfinite(scores), scores, 0.0)



def parse_autosite_output_dir(
    out_dir: Path,
    stem: str,
    structure: CleanedStructure,
    *,
    contact_cutoff_A: float = 4.5,
) -> np.ndarray:
    """Parse AutoSite ``*_summary.csv`` and ``*_cl_NNN.pdb`` fill points to per-residue scores.

    Maps each AutoSite cluster's official default score (``v * buriedness^2 / Rg``
    per ``scoreClusters.py`` ``pepScore=False``) to every receptor residue having at
    least one heavy atom within ``contact_cutoff_A`` of any cluster fill point,
    taking the maximum score per residue.
    """
    n = len(structure.residues)
    scores = np.zeros(n, dtype=np.float64)
    summary_path = out_dir / f"{stem}_summary.csv"
    if not summary_path.exists():
        return scores

    clusters: list[tuple[int, float]] = []
    for line_idx, raw_line in enumerate(summary_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        stripped = raw_line.strip()
        if not stripped or line_idx == 0:
            continue
        parts = stripped.split(",")
        if len(parts) < 7:
            continue
        try:
            cl_num = int(float(parts[0]))
            cl_score = float(parts[6])
        except ValueError:
            continue
        if math.isfinite(cl_score) and cl_score > 0.0:
            clusters.append((cl_num, cl_score))

    if not clusters:
        return scores

    # Pre-collect receptor heavy-atom coordinates per residue
    atom_coords_list: list[np.ndarray] = []
    atom_res_idx_list: list[int] = []
    for idx in range(n):
        atoms = structure.heavy_atoms_by_idx[idx]
        if not atoms:
            atom_coords_list.append(np.asarray(structure.ca_coords[idx], dtype=np.float64))
            atom_res_idx_list.append(idx)
        else:
            for _, _, xyz in atoms:
                atom_coords_list.append(np.asarray(xyz, dtype=np.float64))
                atom_res_idx_list.append(idx)
    if not atom_coords_list:
        return scores

    rec_coords = np.vstack(atom_coords_list)
    rec_res_idx = np.asarray(atom_res_idx_list, dtype=np.int64)
    cutoff_sq = float(contact_cutoff_A) ** 2

    for cl_num, cl_score in clusters:
        cl_pdb = out_dir / f"{stem}_cl_{cl_num:03d}.pdb"
        if not cl_pdb.exists():
            continue
        pts: list[tuple[float, float, float]] = []
        for line in cl_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.startswith(("ATOM", "HETATM")) or len(line) < 54:
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                pts.append((x, y, z))
        if not pts:
            continue

        fill_coords = np.asarray(pts, dtype=np.float64)
        # Bounding-box pre-filter for speed on large proteins
        bb_min = np.min(fill_coords, axis=0) - contact_cutoff_A
        bb_max = np.max(fill_coords, axis=0) + contact_cutoff_A
        in_bb = np.all((rec_coords >= bb_min) & (rec_coords <= bb_max), axis=1)
        cand_idx = np.flatnonzero(in_bb)
        if cand_idx.size == 0:
            continue

        diff = rec_coords[cand_idx, None, :] - fill_coords[None, :, :]
        min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
        hit_atoms = cand_idx[min_d2 <= cutoff_sq]
        if hit_atoms.size == 0:
            continue
        for res_i in np.unique(rec_res_idx[hit_atoms]):
            if cl_score > scores[int(res_i)]:
                scores[int(res_i)] = cl_score

    return np.where(np.isfinite(scores), scores, 0.0)



# ---------------------------------------------------------------------------
# Solver 2: PyKVFinderSolver (pyKVFinder, GPL-3.0)
# ---------------------------------------------------------------------------

_PYKVFINDER_RUNNER_SCRIPT = """
import json
import sys
import pyKVFinder

pdb_path = sys.argv[1]
out_json = sys.argv[2]

res = pyKVFinder.run_workflow(
    pdb_path,
    step=0.6,
    probe_in=1.4,
    probe_out=4.0,
    removal_distance=2.4,
    volume_cutoff=5.0,
    include_depth=True,
    include_hydropathy=True,
    hydrophobicity_scale="EisenbergWeiss",
    surface="SES",
    nthreads=1,
)

if res is None:
    payload = {"ncav": 0, "volume": {}, "avg_depth": {}, "max_depth": {}, "avg_hydropathy": {}, "residues": {}}
else:
    payload = {
        "ncav": int(res.ncav),
        "volume": {str(k): float(v) for k, v in (res.volume or {}).items() if isinstance(v, (int, float))},
        "avg_depth": {str(k): float(v) for k, v in (res.avg_depth or {}).items() if isinstance(v, (int, float))},
        "max_depth": {str(k): float(v) for k, v in (res.max_depth or {}).items() if isinstance(v, (int, float))},
        "avg_hydropathy": {
            str(k): float(v) for k, v in (res.avg_hydropathy or {}).items() if isinstance(v, (int, float))
        },
        "residues": {str(k): [[str(x) for x in r] for r in v] for k, v in (res.residues or {}).items()},
    }

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(payload, fh)
"""


class PyKVFinderSolver:
    """pyKVFinder dual-probe 3D Cartesian grid cavities (Guerra et al. 2021)."""

    def __init__(
        self,
        *,
        biophys_python: Path | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._biophys_python = biophys_python
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="pykvfinder",
            family="geometry_pockets",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "pyKVFinder 0.9.7",
                "step_A": 0.6,
                "probe_in_A": 1.4,
                "probe_out_A": 4.0,
                "removal_distance_A": 2.4,
                "volume_cutoff_A3": 5.0,
                "surface": "SES",
                "hydrophobicity_scale": "EisenbergWeiss",
                "score_aggregation": "max_over_lining_cavities_of_volume",
                "uses_force_field": False,
                "emits_connectivity_matrix": False,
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "PyKVFinderSolver requires heavy-atom van der Waals coordinates (Tier R1/R2); "
                "Tier R3 C-alpha-only structures are unsupported."
            )

        n = len(structure.residues)
        py_exe = self._biophys_python if self._biophys_python is not None else biophys_python_path()
        if not py_exe.exists():
            raise FileNotFoundError(f"Biophys Python interpreter not found at {py_exe}")

        canon = canonicalize_se3_structure(structure)
        with tempfile.TemporaryDirectory(prefix="pykvfinder_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / f"{structure.pdb_id.lower() or 'apo'}.pdb"
            out_json = tmp / "pykvfinder_out.json"
            residue_map = write_cleaned_pdb(canon, pdb_path)

            proc = subprocess.run(
                [str(py_exe), "-c", _PYKVFINDER_RUNNER_SCRIPT, str(pdb_path), str(out_json)],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"pyKVFinder failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[-400:]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores = parse_pykvfinder_output_json(payload, residue_map, n)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )



# ---------------------------------------------------------------------------
# Solver 3: AutoSiteSolver (ADFRsuite 1.0 / AutoGrid4, LGPL/GPL)
# ---------------------------------------------------------------------------


class AutoSiteSolver:
    """AutoSite physical AutoDock4 affinity-grid probes (Ravindranath & Sanner 2016)."""

    def __init__(
        self,
        *,
        prepare_receptor_bin: Path | None = None,
        autosite_bin: Path | None = None,
        contact_cutoff_A: float = 4.5,
        timeout_sec: float | None = None,
    ) -> None:
        self._prepare_receptor_bin = prepare_receptor_bin
        self._autosite_bin = autosite_bin
        self._contact_cutoff_A = float(contact_cutoff_A)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="autosite",
            family="affinity_grid_pockets",
            paradigm="classical_physics",
            taxonomy_group="classical",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            uses_se3_canonicalization=True,
            hyperparameters={
                "tool": "AutoSite 1.0.0 / AutoGrid 4.2.7 (ADFRsuite 1.0)",
                "probes": ["C", "OA", "HD"],
                "grid_spacing_A": 1.0,
                "contact_cutoff_A": self._contact_cutoff_A,
                "score_aggregation": "max_autosite_cluster_score_v_buriedness_sq_div_rg_within_4p5A",
                "uses_force_field": True,
                "emits_connectivity_matrix": False,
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
        del graph, orthosteric_keys, seed
        t0 = time.perf_counter()
        if structure.resolution_tier == ResolutionTier.R3:
            raise RuntimeError(
                "AutoSiteSolver requires all-atom coordinates and polar hydrogens for AutoGrid4 maps "
                "(Tier R1/R2); Tier R3 C-alpha-only structures are unsupported."
            )

        prep_exe = (
            self._prepare_receptor_bin
            if self._prepare_receptor_bin is not None
            else adfr_tool_path("prepare_receptor")
        )
        as_exe = self._autosite_bin if self._autosite_bin is not None else adfr_tool_path("autosite")

        canon = canonicalize_se3_structure(structure)
        stem = structure.pdb_id.lower() or "apo"
        with tempfile.TemporaryDirectory(prefix="autosite_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / f"{stem}.pdb"
            pdbqt_path = tmp / f"{stem}.pdbqt"
            as_out = tmp / "as_out"
            as_out.mkdir(parents=True, exist_ok=True)
            write_cleaned_pdb(canon, pdb_path)

            effective_timeout = resolve_solver_timeout_sec(self._timeout_sec)
            p1 = subprocess.run(
                [str(prep_exe), "-r", pdb_path.name, "-o", pdbqt_path.name, "-A", "hydrogens"],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
                check=False,
            )
            if p1.returncode != 0 or not pdbqt_path.exists() or pdbqt_path.stat().st_size == 0:
                raise RuntimeError(
                    f"prepare_receptor failed (exit {p1.returncode}) on {structure.pdb_id}: "
                    f"{(p1.stderr or p1.stdout).strip()[:400]}"
                )

            p2 = subprocess.run(
                [str(as_exe), "-r", pdbqt_path.name, "-o", str(as_out)],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                start_new_session=True,
                check=False,
            )
            if p2.returncode != 0:
                raise RuntimeError(
                    f"autosite failed (exit {p2.returncode}) on {structure.pdb_id}: "
                    f"{(p2.stderr or p2.stdout).strip()[:400]}"
                )

            scores = parse_autosite_output_dir(
                as_out,
                stem,
                canon,
                contact_cutoff_A=self._contact_cutoff_A,
            )

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


__all__ = [
    "AutoSiteSolver",
    "FPocketVolumeSolver",
    "GHECOMSolver",
    "PyKVFinderSolver",
    "parse_autosite_output_dir",
    "parse_fpocket_output_dir",
    "parse_fpocket_volume_dir",
    "parse_ghecom_res_file",
    "parse_pykvfinder_output_json",
    "run_fpocket_on_pdb",
]
