"""Classical + Classical (``H-CC``) Hybrid Allosteric Site Discovery Solvers.

Implements two verified zero-ML ``H-CC`` (Classical + Classical) hybrid solvers under
the canonical ``AllostericSolver`` contract (``paradigm="hybrid_prior"``,
``taxonomy_group="hybrid"``, ``hybrid_subtype="H-CC"``, ``track="B"``,
``uses_external_ml=False``, ``r3_policy="unsupported"``):

1. ``ESSAFPocketSolver`` (``essa_fpocket``; Kaynak, Bahar & Doruker, *CSBJ* 2020,
   DOI ``10.1016/j.csbj.2020.06.020``): Composes official ``ProDy 2.4.1`` heavy-atom
   crowding GNM eigenvalue-shift scanning (``ESSA.scanResidues(enm="gnm")``) with
   ``ESSA.scanPockets()`` + ``ESSA.rankPockets()`` (``FPocket`` Voronoi pockets
   screened by Local Hydrophobic Density ``LHD`` and ranked by ``ESSA_max`` with zero
   FPocket supervised PLS/Drug score).
2. ``APOPSolver`` (``apop``; Kumar, Kaynak, Dorman, Doruker & Jernigan, *Bioinformatics* 2023,
   DOI ``10.1093/bioinformatics/btad275``): Wraps official ``github.com/Ambuj-UF/APOP``
   verbatim, combining ``FPocket`` cavity residue
   lists and Local Hydrophobic Density (``val[7]``, zero FPocket PLS/Drug score) with
   ``GNM`` ($R_c = 10$ A, intra-pocket $\\gamma = 10$) perturbation eigenvalue shifts
   $s_p = (z_p + z_{h_p}) / 2$ across all chains (``chain="All"``).

Every external subprocess runs strictly inside ``tempfile.TemporaryDirectory()``
with ``cwd=tmpdir`` so zero scratch files leak into the repository.
"""

from __future__ import annotations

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

from allostery._shared import (
    PRODY_COMPAT_SHIM,
    biophys_python_path,
    build_pdb_residue_lookup,
    canonicalize_se3_structure,
    is_ca_only_structure,
    resolve_solver_timeout_sec,
    resolve_tool,
    tools_root,
    write_cleaned_pdb,
)
from allostery.interface import AllostericSolver, SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle

# ---------------------------------------------------------------------------
# 1. ESSAFPocketSolver (ProDy 2.4.1 ESSA.scanPockets + rankPockets, H-CC)
# ---------------------------------------------------------------------------

_ESSA_FPOCKET_WORKER_SCRIPT = (
    "import json\nimport subprocess\nimport sys\nfrom pathlib import Path\nimport numpy as np\n"
    + PRODY_COMPAT_SHIM
    + r"""
pdb_path = Path(sys.argv[1])
cutoff = float(sys.argv[2])
n_modes = int(sys.argv[3])
out_json = Path(sys.argv[4])

ag = prody.parsePDB(str(pdb_path))
if ag is None:
    raise RuntimeError(f"ProDy failed to parse {pdb_path}")
ag.setTitle("target")

essa = prody.ESSA()
essa.setSystem(ag, lowmem=True)
essa.scanResidues(n_modes=n_modes, enm="gnm", cutoff=cutoff)

# Pre-check fpocket pocket detection so 0-pocket structures exit cleanly
prody.writePDB("target_pro", essa._heavy)
fp_proc = subprocess.run(
    ["fpocket", "-f", "target_pro.pdb"],
    cwd=str(Path.cwd()),
    capture_output=True,
    text=True,
    check=False,
)
pockets_dir = Path("target_pro_out") / "pockets"
pocket_pdbs = sorted(pockets_dir.glob("pocket*_atm.pdb")) if pockets_dir.exists() else []
if fp_proc.returncode != 0 or not pocket_pdbs:
    payload = {
        "n_pockets": 0,
        "ranked_pockets": [],
        "all_pockets": [],
    }
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    sys.exit(0)

# scanPockets reuses existing target_pro_out directory cleanly
essa.scanPockets()

# Guard 1-pocket / zero-variance LHD z-score NaN before calling official rankPockets()
df_zs = essa.getPocketZscores()
lhd_arr = np.asarray(df_zs["LHD"].to_numpy(dtype=float), dtype=np.float64)
if not np.all(np.isfinite(lhd_arr)):
    df_zs["LHD"] = np.where(np.isfinite(lhd_arr), lhd_arr, 0.0)
essa_max_arr = np.asarray(df_zs["ESSA_max"].to_numpy(dtype=float), dtype=np.float64)
if not np.all(np.isfinite(essa_max_arr)):
    df_zs["ESSA_max"] = np.where(np.isfinite(essa_max_arr), essa_max_arr, 0.0)

essa.rankPockets()
ranked_idx = [int(p) for p in essa._idx_max.tolist()]

def _pocket_residues(pocket_num: int) -> list[list[object]]:
    pfile = pockets_dir / f"pocket{pocket_num}_atm.pdb"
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
        ic = line[26].strip()
        seen.add((ch, rs, ic))
    return [[ch, rs, ic] for ch, rs, ic in sorted(seen)]

ranked_pockets = []
for rank_pos, pnum in enumerate(ranked_idx, start=1):
    row = df_zs.loc[pnum]
    ranked_pockets.append(
        {
            "rank": rank_pos,
            "pocket_id": int(pnum),
            "essa_max": float(row["ESSA_max"]),
            "essa_med": float(row["ESSA_med"]),
            "lhd_zscore": float(row["LHD"]),
            "residues": _pocket_residues(int(pnum)),
        }
    )

all_pockets = []
for pnum in df_zs.index.tolist():
    row = df_zs.loc[pnum]
    all_pockets.append(
        {
            "pocket_id": int(pnum),
            "essa_max": float(row["ESSA_max"]),
            "essa_med": float(row["ESSA_med"]),
            "lhd_zscore": float(row["LHD"]),
            "residues": _pocket_residues(int(pnum)),
        }
    )

payload = {
    "n_pockets": int(len(df_zs)),
    "ranked_pockets": ranked_pockets,
    "all_pockets": all_pockets,
}
out_json.write_text(json.dumps(payload), encoding="utf-8")
"""
)


def parse_essa_fpocket_payload(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Convert ``ESSA.scanPockets`` + ``rankPockets`` JSON payload into per-residue scores.

    Preserves exact official ProDy ``ESSA.rankPockets()`` rounding and ordering
    (``prody/dynamics/essa.py:559-562``): ``ESSA_max`` rounded to 1 decimal place
    (``round(essa_max, 1)``), tie-broken by ``LHD`` rounded to 2 decimal places
    (``round(lhd_z, 2)``) via a strictly monotone bounded offset in ``(0, 0.05)``
    that can never cross a ``0.1`` rounded ``ESSA_max`` tier, with exact ``rank``
    order breaking identical ``(essa_r, lhd_r)`` ties. Non-passing pockets and
    non-pocket background residues receive ``0.0``; each residue inherits the max
    score across all ``LHD``-passing pockets it lines.
    """
    scores = np.zeros(n_residues, dtype=np.float64)
    ranked = payload.get("ranked_pockets") or []
    if not ranked:
        return scores

    lookup = build_pdb_residue_lookup(residue_map)
    valid_entries: list[tuple[int, float, float, list[Any]]] = []
    for idx, item in enumerate(ranked):
        raw_rank = item.get("rank")
        rank_key = int(raw_rank) if raw_rank is not None else idx + 1
        essa_max = float(item.get("essa_max", 0.0))
        lhd_z = float(item.get("lhd_zscore", 0.0))
        if not math.isfinite(essa_max):
            essa_max = 0.0
        if not math.isfinite(lhd_z):
            lhd_z = 0.0
        essa_r = round(essa_max, 1)
        lhd_r = round(lhd_z, 2)
        res_list = item.get("residues") or []
        valid_entries.append((rank_key, essa_r, lhd_r, res_list))

    if not valid_entries:
        return scores

    valid_entries.sort(key=lambda e: (-e[1], -e[2], e[0]))
    n_entries = len(valid_entries)
    min_essa_r = min(e[1] for e in valid_entries)
    offset = max(0.0, -min_essa_r) + 1.0

    for pos, (_rank_key, essa_r, lhd_r, res_list) in enumerate(valid_entries):
        # Strictly monotone in (round(ESSA_max, 1), round(LHD, 2), rank):
        # lhd_tie lies strictly inside (0.0, 0.05) < 0.1 tier step; rank_eps < 1e-8
        # breaks only exact (essa_r, lhd_r) ties in official essa._idx_max order.
        lhd_tie = 0.025 * (1.0 + math.tanh(lhd_r / 10.0))
        rank_eps = 1e-9 * float(n_entries - pos) / float(max(1, n_entries))
        pocket_score = offset + essa_r + lhd_tie + rank_eps
        if not math.isfinite(pocket_score) or pocket_score <= 0.0:
            pocket_score = 1e-6
        for entry in res_list:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            ch = str(entry[0]).strip()
            try:
                rs = int(entry[1])
            except (TypeError, ValueError):
                continue
            ic = str(entry[2]).strip() if len(entry) >= 3 else ""
            orig_idx = lookup.get((ch, rs, ic))
            if orig_idx is None:
                orig_idx = lookup.get((ch, rs, ""))
            if orig_idx is not None and pocket_score > scores[orig_idx]:
                scores[orig_idx] = pocket_score

    return np.where(np.isfinite(scores), scores, 0.0)


class ESSAFPocketSolver(AllostericSolver):
    """Official ProDy 2.4.1 ``ESSA.scanPockets`` + ``rankPockets`` (Kaynak et al. 2020; ``H-CC``)."""

    def __init__(
        self,
        *,
        cutoff: float = 10.0,
        n_modes: int = 10,
        biophys_python: Path | None = None,
        fpocket_bin: Path | None = None,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 0.000199,
    ) -> None:
        self._cutoff = float(cutoff)
        self._n_modes = int(n_modes)
        self._biophys_python = biophys_python
        self._fpocket_bin = fpocket_bin
        self._canonicalize = bool(canonicalize_se3)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="essa_fpocket",
            family="elastic_cavity_hybrid",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "tool": "ProDy 2.4.1 ESSA.scanPockets + rankPockets + FPocket 4.2.3",
                "citation": "Kaynak, Bahar & Doruker (2020), CSBJ 18:1577-1586, DOI: 10.1016/j.csbj.2020.06.020",
                "enm": "gnm",
                "cutoff_A": self._cutoff,
                "n_modes": self._n_modes,
                "lhd_filter": "LHD>=0 if count(LHD>=0)>=N/4 else LHD>=quantile(0.85)",
                "ranking_metric": "round(ESSA_max, 1) with round(LHD, 2) tie-break matching ProDy ESSA.rankPockets()",
                "uses_fpocket_ml_score": False,
                "one_pocket_lhd_nan_guard": True,
                "canonicalized_for_se3": self._canonicalize,
                "raw_native_se3_drift_ref": "5MO4 (seed=42)",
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
            raise ValueError("ESSAFPocketSolver requires a non-empty CleanedStructure.")
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "ESSAFPocketSolver requires all-atom heavy coordinates for FPocket + ProDy ESSA "
                "(Tier R1/R2); Tier R3 C-alpha-only structures are unsupported."
            )

        py_exe = self._biophys_python if self._biophys_python is not None else biophys_python_path()
        if not py_exe.exists():
            raise FileNotFoundError(f"Biophys Python interpreter not found at {py_exe}")
        fpocket_exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        env = os.environ.copy()
        env["PATH"] = f"{fpocket_exe.parent}{os.pathsep}{env.get('PATH', '')}"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"

        with tempfile.TemporaryDirectory(prefix="essa_fpocket_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_path = tmp / "target.pdb"
            out_json = tmp / "essa_fpocket_out.json"
            worker_py = tmp / "run_essa_fpocket.py"
            residue_map = write_cleaned_pdb(
                work_struct,
                pdb_path,
                sequential_resseq=True,
                preserve_order=not self._canonicalize,
            )
            worker_py.write_text(_ESSA_FPOCKET_WORKER_SCRIPT, encoding="utf-8")

            proc = subprocess.run(
                [
                    str(py_exe),
                    str(worker_py),
                    str(pdb_path),
                    str(self._cutoff),
                    str(self._n_modes),
                    str(out_json),
                ],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"ProDy ESSA+FPocket failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[-600:]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores = parse_essa_fpocket_payload(payload, residue_map, n)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


# ---------------------------------------------------------------------------
# 2. APOPSolver (Official Ambuj-UF/APOP verbatim wrapper, H-CC)
# ---------------------------------------------------------------------------

_APOP_WORKER_SCRIPT = r"""
import json
import math
import sys
from pathlib import Path
import numpy as np

apop_repo = Path(sys.argv[1])
pdb_name = sys.argv[2]
cutoff = float(sys.argv[3])
out_json = Path(sys.argv[4])

sys.path.insert(0, str(apop_repo))
from src.allostery import Allostery  # noqa: E402
from src.gnm import GNM  # noqa: E402

model = Allostery(pdb_name, pdbid=None, chain="All", cutoff=cutoff, active_site=[])
model.pull_pockets()

if not getattr(model, "pocket_data", None):
    out_json.write_text(json.dumps({"n_pockets": 0, "pockets": []}), encoding="utf-8")
    sys.exit(0)

model.prep_mol()
model_normal = GNM(model.coords, model.calpha, model.tip, model.coord_tips, cutoff=model.cutoff)
eigen_vectors_l, eigen_values_l = model_normal.calculate_modes()

# Run official upstream Allostery.psse_poc verbatim (zero alteration to mode-matching)
raw_psse = {}
for pkey in sorted(model.pocket_data.keys()):
    raw_psse[pkey] = float(model.psse_poc(eigen_values_l, eigen_vectors_l, model.pocket_data[pkey]))

psse_vals = np.asarray(list(raw_psse.values()), dtype=np.float64)
psse_mean = float(np.mean(psse_vals))
psse_std = float(np.std(psse_vals))
if psse_std > 0.0 and math.isfinite(psse_std):
    store_psse = {k: float((v - psse_mean) / psse_std) for k, v in raw_psse.items()}
else:
    # Thin 1-pocket / zero-variance NaN safety guard only
    store_psse = {k: 0.0 for k in raw_psse}

all_pocket_features = model.pull_pocket_features()
hydro_dict = {key: float(val[7]) for key, val in all_pocket_features.items()}
hydro_vals = np.asarray(list(hydro_dict.values()), dtype=np.float64)
hydro_mean = float(np.mean(hydro_vals))
hydro_std = float(np.std(hydro_vals))
if hydro_std > 0.0 and math.isfinite(hydro_std):
    hydro_zscore = {k: float((v - hydro_mean) / hydro_std) for k, v in hydro_dict.items()}
else:
    hydro_zscore = {k: 0.0 for k in hydro_dict}

pockets_out = []
for pkey in sorted(store_psse.keys()):
    pbase = Path(pkey).name.removesuffix("_atm.pdb")
    hz = hydro_zscore.get(pbase, 0.0)
    apop_score = float(np.mean([store_psse[pkey], hz]))
    res_list = sorted(set(str(r) for r in model.pocket_data[pkey]))
    pockets_out.append(
        {
            "pocket_file": Path(pkey).name,
            "pocket_key": pbase,
            "apop_score": apop_score,
            "psse_zscore": float(store_psse[pkey]),
            "lhd_zscore": float(hz),
            "residues": res_list,
        }
    )

pockets_out.sort(key=lambda item: (-item["apop_score"], item["pocket_file"]))
out_json.write_text(
    json.dumps({"n_pockets": len(pockets_out), "pockets": pockets_out}),
    encoding="utf-8",
)
"""


def _parse_apop_residue_token(token: str) -> tuple[str, int] | None:
    """Parse APOP residue token ``'<resnum><chain>'`` (e.g. ``'106A'``) into ``(chain, resnum)``."""
    tok = token.strip()
    if len(tok) < 2:
        return None
    chain = tok[-1]
    try:
        resseq = int(tok[:-1])
    except ValueError:
        return None
    return chain, resseq


def parse_apop_payload(
    payload: dict[str, Any],
    residue_map: list[dict[str, Any]],
    n_residues: int,
) -> np.ndarray:
    """Convert APOP JSON output into strictly finite per-residue scores.

    Because APOP scores ``s_p = (z_psse + z_lhd) / 2`` are z-score averages that can be
    negative for lower-ranked pockets, all detected pockets are shifted uniformly by
    ``offset = max(0.0, -min_s) + 1.0`` so every detected pocket ranks strictly above
    non-pocket background (``0.0``) while preserving exact pocket-score differences and
    exact APOP ranking order. Each residue inherits the max across pockets it lines.
    """
    scores = np.zeros(n_residues, dtype=np.float64)
    pockets = payload.get("pockets") or []
    if not pockets:
        return scores

    lookup = build_pdb_residue_lookup(residue_map)
    parsed_pockets: list[tuple[float, list[str]]] = []
    for item in pockets:
        val = float(item.get("apop_score", 0.0))
        if not math.isfinite(val):
            val = 0.0
        parsed_pockets.append((val, list(item.get("residues") or [])))

    if not parsed_pockets:
        return scores

    min_score = min(p[0] for p in parsed_pockets)
    offset = max(0.0, -min_score) + 1.0

    for raw_score, res_tokens in parsed_pockets:
        shifted = offset + raw_score
        if not math.isfinite(shifted) or shifted <= 0.0:
            shifted = 1e-6
        for tok in res_tokens:
            parsed = _parse_apop_residue_token(str(tok))
            if parsed is None:
                continue
            ch, rs = parsed
            orig_idx = lookup.get((ch, rs, ""))
            if orig_idx is not None and shifted > scores[orig_idx]:
                scores[orig_idx] = shifted

    return np.where(np.isfinite(scores), scores, 0.0)


class APOPSolver(AllostericSolver):
    """Official ``Ambuj-UF/APOP`` verbatim wrapper (Kumar et al. 2023; ``H-CC``)."""

    def __init__(
        self,
        *,
        cutoff: float = 10.0,
        apop_repo: Path | None = None,
        biophys_python: Path | None = None,
        fpocket_bin: Path | None = None,
        canonicalize_se3: bool = True,
        timeout_sec: float | None = None,
        raw_native_se3_drift: float = 1.006453,
    ) -> None:
        self._cutoff = float(cutoff)
        self._apop_repo = apop_repo
        self._biophys_python = biophys_python
        self._fpocket_bin = fpocket_bin
        self._canonicalize = bool(canonicalize_se3)
        self._timeout_sec = float(timeout_sec) if timeout_sec is not None else None
        self.metadata = SolverMetadata(
            solver_name="apop",
            family="elastic_cavity_hybrid",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            r3_policy="unsupported",
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=self._canonicalize,
            raw_native_se3_drift=float(raw_native_se3_drift),
            hyperparameters={
                "tool": "APOP (github.com/Ambuj-UF/APOP + FPocket 4.2.3)",
                "citation": "Kumar, Kaynak, Dorman, Doruker & Jernigan (2023), Bioinformatics 39(5):btad275, DOI: 10.1093/bioinformatics/btad275",
                "gnm_cutoff_A": self._cutoff,
                "gamma_normal": 1.0,
                "raw_native_se3_drift_ref": "5MO4 (seed=42)",
                "gamma_pocket": 10.0,
                "fpocket_feature_index": 7,
                "fpocket_feature_name": "Mean local hydrophobic density (zero FPocket PLS/Drug score)",
                "uses_fpocket_ml_score": False,
                "chain": "All",
                "one_pocket_std_zero_nan_guard": True,
                "canonicalized_for_se3": self._canonicalize,
                "r3_compatible": False,
                "upstream_disclosures": {
                    "policy": "Verbatim upstream mode-matching preserved; thin 1-pocket std==0 NaN guard added",
                    "allostery_py_170_197": "Unguarded numpy.std(...) division in psse_dict and hydro_zscore causes NaN on 1-pocket or uniform-variance targets (guarded safely -> 0.0).",
                    "allostery_py_219_227": "Upstream slices perturbed eigenvectors [1:10] (9 modes) rather than paper Section 2.2.2's 15 modes (preserved verbatim).",
                    "allostery_py_220_225": "Upstream resets rem_mode=None before eigen_vectors2.pop(rem_mode), triggering silently caught TypeError and non-injective mode matching (preserved verbatim).",
                },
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
        n = len(structure.residues)
        if n == 0:
            raise ValueError("APOPSolver requires a non-empty CleanedStructure.")
        if is_ca_only_structure(structure):
            raise RuntimeError(
                "APOPSolver requires all-atom heavy coordinates for FPocket + APOP GNM "
                "(Tier R1/R2); Tier R3 C-alpha-only structures are unsupported."
            )

        apop_repo = self._apop_repo if self._apop_repo is not None else tools_root() / "repos" / "APOP"
        if not (apop_repo / "src" / "allostery.py").exists():
            raise FileNotFoundError(
                f"Official APOP repository not found at {apop_repo}. "
                "Clone https://github.com/Ambuj-UF/APOP into .tools/repos/APOP."
            )
        py_exe = self._biophys_python if self._biophys_python is not None else biophys_python_path()
        if not py_exe.exists():
            raise FileNotFoundError(f"Biophys Python interpreter not found at {py_exe}")
        fpocket_exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")

        work_struct = canonicalize_se3_structure(structure) if self._canonicalize else structure
        env = os.environ.copy()
        env["PATH"] = f"{fpocket_exe.parent}{os.pathsep}{env.get('PATH', '')}"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"

        with tempfile.TemporaryDirectory(prefix="apop_") as tmpdir:
            tmp = Path(tmpdir)
            pdb_name = "target.pdb"
            pdb_path = tmp / pdb_name
            out_json = tmp / "apop_out.json"
            worker_py = tmp / "run_apop.py"
            residue_map = write_cleaned_pdb(
                work_struct,
                pdb_path,
                sequential_resseq=True,
                preserve_order=not self._canonicalize,
            )
            worker_py.write_text(_APOP_WORKER_SCRIPT, encoding="utf-8")

            proc = subprocess.run(
                [
                    str(py_exe),
                    str(worker_py),
                    str(apop_repo),
                    pdb_name,
                    str(self._cutoff),
                    str(out_json),
                ],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=resolve_solver_timeout_sec(self._timeout_sec),
                start_new_session=True,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"APOP failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[-600:]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        scores = parse_apop_payload(payload, residue_map, n)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[r.key for r in structure.residues],
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=max(0.0, time.perf_counter() - t0),
        )


__all__ = [
    "APOPSolver",
    "ESSAFPocketSolver",
    "parse_apop_payload",
    "parse_essa_fpocket_payload",
]
