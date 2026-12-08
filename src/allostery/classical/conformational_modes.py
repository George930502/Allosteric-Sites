"""Classical All-Atom Conformational Mode & Cryptic Pocket Opening Solvers (COVIB).

Implements ``COVIBPaperFaithfulSolver`` (``covib_allatom_zigzag_fpocket``;
Szalai et al. 2026) using OpenMM ``amber14-all`` + ``implicit/obc2`` GB
matrix-free Lanczos all-atom normal modes, collectivity selection, iterative
ZIG-ZAG curvilinear flexing, and pure-geometric MIT FPocket scoring (with
automatic Cα ANM mode-flexing fallback on Tier R3).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from allostery.classical._shared import (
    REPO_ROOT,
    biophys_python_path,
    canonical_permutation,
    canonicalize_se3_structure,
    resolve_tool,
    structure_coord_hash,
    write_cleaned_pdb,
)
from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

_DEFAULT_COVIB_CACHE_DIR: Path = REPO_ROOT / "outputs" / "cache" / "covib_allatom"


# ---------------------------------------------------------------------------
# 2. COVIB Paper-Faithful (Szalai et al. 2026) — OpenMM Lanczos HVP + ZIG-ZAG + FPocket
# ---------------------------------------------------------------------------

_COVIB_WORKER_SCRIPT = r'''
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import openmm
from openmm import LangevinMiddleIntegrator, app, unit
from pdbfixer import PDBFixer
from scipy.linalg import eigh_tridiagonal

_SCORE_RE = re.compile(r"HEADER\s+0\s+-\s+Pocket\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?)")


def _write_heavy_pdb(heavy_atoms, coords_A: np.ndarray, out_p: Path) -> None:
    lines = []
    serial = 1
    for a in heavy_atoms:
        r = a.residue
        ch = (r.chain.id or "A")[:1]
        try:
            rseq = int(r.id)
        except ValueError:
            rseq = r.index + 1
        ic = (r.insertionCode or " ")[:1]
        el = a.element.symbol.upper()[:2]
        an = a.name.strip()[:4]
        af = f"{an:<4s}" if (len(an) == 4 or len(el) == 2) else f" {an:<3s}"
        x, y, z = coords_A[a.index]
        lines.append(
            f"ATOM  {serial % 100000:5d} {af} {r.name[:3]:>3s} {ch:1s}{rseq:4d}{ic:1s}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}  "
        )
        serial += 1
    lines.append("END")
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _zigzag_worker(args):
    (
        fixed_pdb_str,
        pos0_nm,
        dirs_chunk,
        conf_ids,
        work_dir_str,
        n_zig_steps,
        step_amp_nm,
        zag_max_iter,
        zag_tol_kj_mol_nm,
        n_threads,
    ) = args
    pdb = app.PDBFile(fixed_pdb_str)
    ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2 * unit.nanometer,
    )
    plat = openmm.Platform.getPlatformByName("CPU")
    integrator = LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    sim = app.Simulation(
        pdb.topology,
        system,
        integrator,
        plat,
        {"Threads": str(n_threads), "DeterministicForces": "true"},
    )
    zag_tol = float(zag_tol_kj_mol_nm) * unit.kilojoule_per_mole / unit.nanometer

    heavy_atoms = [
        a for a in pdb.topology.atoms() if a.element is not None and a.element.symbol != "H"
    ]
    out_paths = []
    work_dir = Path(work_dir_str)
    for c_idx, d_nm in zip(conf_ids, dirs_chunk):
        cur = pos0_nm.copy()
        for _ in range(n_zig_steps):
            cur = cur + step_amp_nm * d_nm
            sim.context.setPositions(cur * unit.nanometer)
            sim.minimizeEnergy(tolerance=zag_tol, maxIterations=zag_max_iter)
            cur = (
                sim.context.getState(getPositions=True)
                .getPositions(asNumpy=True)
                .value_in_unit(unit.nanometer)
                .astype(np.float64)
            )
        cpath = work_dir / f"conf_{c_idx:03d}.pdb"
        _write_heavy_pdb(heavy_atoms, cur * 10.0, cpath)
        out_paths.append(str(cpath))
    return out_paths


def main() -> None:
    pdb_in = Path(sys.argv[1])
    fpocket_bin = sys.argv[2]
    n_conf = int(sys.argv[3])
    n_lanczos_modes = int(sys.argv[4])
    n_modes = int(sys.argv[5])
    n_zig_steps = int(sys.argv[6])
    zag_max_iter = int(sys.argv[7])
    seed = int(sys.argv[8])
    work_dir = Path(sys.argv[9])
    res_map_json = Path(sys.argv[10])
    out_json = Path(sys.argv[11])

    residue_map = json.loads(res_map_json.read_text(encoding="utf-8"))
    n_res = len(residue_map)
    lookup = {
        (str(e["pdb_chain"]), int(e["resseq"]), str(e["icode"])): int(e["idx"])
        for e in residue_map
    }

    def _run_and_parse_fpocket(pdb_path_str: str) -> np.ndarray:
        pdb_path = Path(pdb_path_str)
        subprocess.run(
            [fpocket_bin, "-f", pdb_path.name],
            cwd=str(pdb_path.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        pockets_dir = pdb_path.parent / f"{pdb_path.stem}_out" / "pockets"
        p_scores = np.zeros(n_res, dtype=np.float64)
        if not pockets_dir.exists():
            return p_scores
        for pf in sorted(pockets_dir.glob("pocket*_atm.pdb")):
            txt = pf.read_text(encoding="utf-8", errors="ignore")
            sm = _SCORE_RE.search(txt)
            val = float(sm.group(1)) if sm else 0.0
            if not math.isfinite(val) or val < 0.0:
                val = 0.0
            seen = set()
            for line in txt.splitlines():
                if not line.startswith("ATOM  ") or len(line) < 27:
                    continue
                ch = line[21].strip()
                try:
                    rseq = int(line[22:26].strip())
                except ValueError:
                    continue
                ic = line[26].strip()
                idx = lookup.get((ch, rseq, ic))
                if idx is None:
                    idx = lookup.get((ch, rseq, ""))
                if idx is not None:
                    seen.add(idx)
            for idx in seen:
                if val > p_scores[idx]:
                    p_scores[idx] = val
        return p_scores

    # 1. Static apo reference pure geometric FPocket Pocket Score (HEADER 0, zero ML)
    score_apo = _run_and_parse_fpocket(str(pdb_in))

    # 2. Sanitize modified residue atom names (e.g. MSE->MET SE->SD, drop phosphate atoms)
    san_pdb = work_dir / "sanitized.pdb"
    san_lines = []
    for line in pdb_in.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  "):
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            if rname == "MET" and aname == "SE":
                line = line[:12] + " SD " + line[16:76] + " S  "
            elif aname in ("P", "O1P", "O2P", "O3P", "OP1", "OP2", "OP3"):
                continue
        san_lines.append(line)
    san_pdb.write_text("\n".join(san_lines) + "\n", encoding="utf-8")

    # 3. Build AMBER amber14-all + OBC2 Generalized Born system via PDBFixer + OpenMM
    fixer = PDBFixer(filename=str(san_pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)

    fixed_pdb = work_dir / "fixed.pdb"
    with fixed_pdb.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)

    ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        fixer.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2 * unit.nanometer,
    )
    n_atoms = system.getNumParticles()
    masses = np.array(
        [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_atoms)],
        dtype=np.float64,
    )
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(np.maximum(masses, 1.0)), 3)
    sqrt_m = np.sqrt(np.maximum(masses, 1.0))

    n_cpus = os.cpu_count() or 4
    plat = openmm.Platform.getPlatformByName("CPU")
    integrator = LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    sim = app.Simulation(
        fixer.topology,
        system,
        integrator,
        plat,
        {"Threads": str(min(12, n_cpus)), "DeterministicForces": "true"},
    )
    sim.context.setPositions(fixer.positions)
    sim.minimizeEnergy(
        tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=300
    )
    pos0 = (
        sim.context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
        .astype(np.float64)
    )
    pos0_flat = pos0.ravel()

    # 4. Matrix-free Lanczos all-atom mass-weighted Hessian via central finite-difference HVP
    com = np.sum(pos0 * masses[:, None], axis=0) / max(float(np.sum(masses)), 1e-12)
    rel = pos0 - com
    rb = np.zeros((3 * n_atoms, 6), dtype=np.float64)
    for k in range(3):
        rb[k::3, k] = sqrt_m
    rb[:, 3] = (
        np.column_stack([np.zeros(n_atoms), -rel[:, 2], rel[:, 1]]) * sqrt_m[:, None]
    ).ravel()
    rb[:, 4] = (
        np.column_stack([rel[:, 2], np.zeros(n_atoms), -rel[:, 0]]) * sqrt_m[:, None]
    ).ravel()
    rb[:, 5] = (
        np.column_stack([-rel[:, 1], rel[:, 0], np.zeros(n_atoms)]) * sqrt_m[:, None]
    ).ravel()
    Q_rb, _ = np.linalg.qr(rb)

    eps0 = 5e-4  # nm * sqrt(Da)

    def _hvp(z: np.ndarray) -> np.ndarray:
        z = z - Q_rb @ (Q_rb.T @ z)
        zn = float(np.linalg.norm(z))
        if zn < 1e-14:
            return np.zeros_like(z)
        eps_eff = eps0 / zn
        dz = eps_eff * (inv_sqrt_m * z)
        sim.context.setPositions((pos0_flat + dz).reshape(n_atoms, 3))
        f_plus = (
            sim.context.getState(getForces=True)
            .getForces(asNumpy=True)
            .value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            .ravel()
        )
        sim.context.setPositions((pos0_flat - dz).reshape(n_atoms, 3))
        f_minus = (
            sim.context.getState(getForces=True)
            .getForces(asNumpy=True)
            .value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            .ravel()
        )
        hv = inv_sqrt_m * ((f_minus - f_plus) / (2.0 * eps_eff))
        return hv - Q_rb @ (Q_rb.T @ hv)

    dim = 3 * n_atoms
    m_target = min(n_lanczos_modes, max(1, dim - 6))
    k_lanczos = min(max(2 * m_target, 40), dim - 6)
    V = np.zeros((dim, k_lanczos), dtype=np.float64)
    alphas = np.zeros(k_lanczos, dtype=np.float64)
    betas = np.zeros(max(k_lanczos - 1, 1), dtype=np.float64)

    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim)
    v -= Q_rb @ (Q_rb.T @ v)
    v_norm = float(np.linalg.norm(v))
    v = v / max(v_norm, 1e-12)

    k_actual = k_lanczos
    for j in range(k_lanczos):
        V[:, j] = v
        w = _hvp(v)
        alphas[j] = float(np.dot(v, w))
        if j == k_lanczos - 1:
            break
        # Full two-pass CGS reorthogonalization
        w -= V[:, : j + 1] @ (V[:, : j + 1].T @ w)
        w -= V[:, : j + 1] @ (V[:, : j + 1].T @ w)
        w -= Q_rb @ (Q_rb.T @ w)
        b = float(np.linalg.norm(w))
        betas[j] = b
        if b < 1e-12:
            k_actual = j + 1
            break
        v = w / b

    if k_actual >= 2:
        _, evecs_T = eigh_tridiagonal(alphas[:k_actual], betas[: k_actual - 1])
    else:
        evecs_T = np.ones((1, 1), dtype=np.float64)

    m_keep = min(m_target, k_actual)
    modes_mw = V[:, :k_actual] @ evecs_T[:, :m_keep]
    modes_cart = (modes_mw * inv_sqrt_m[:, None]).T.reshape(m_keep, n_atoms, 3)

    # 5. Select top n_modes most collective all-atom modes by collectivity index kappa_m
    kappas = np.zeros(m_keep, dtype=np.float64)
    for m in range(m_keep):
        flat = modes_cart[m].ravel()
        nz = np.flatnonzero(np.abs(flat) > 1e-10)
        if nz.size > 0 and flat[int(nz[0])] < 0.0:
            modes_cart[m] *= -1.0
        d2 = np.sum(modes_cart[m] ** 2, axis=1)
        p = d2 / max(float(np.sum(d2)), 1e-30)
        p_nz = p[p > 1e-30]
        kappas[m] = float(np.exp(-np.sum(p_nz * np.log(p_nz))) / max(n_atoms, 1))

    n_sel = min(n_modes, m_keep)
    top_idx = np.argsort(kappas)[::-1][:n_sel]
    sel_modes = modes_cart[top_idx]

    heavy_idx = np.array(
        [a.index for a in fixer.topology.atoms() if a.element is not None and a.element.symbol != "H"],
        dtype=np.int64,
    )
    for m in range(sel_modes.shape[0]):
        rms = float(np.sqrt(np.mean(np.sum(sel_modes[m, heavy_idx] ** 2, axis=1))))
        if rms > 1e-12:
            sel_modes[m] /= rms

    # 6. Random trixer (-1, 0, +1) & mixer (U[-1, 1]) +/- pairs
    n_pairs = max(1, n_conf // 2)
    n_trixer = n_pairs // 2
    n_mixer = n_pairs - n_trixer
    directions = []
    for _ in range(n_trixer):
        c = rng.choice([-1.0, 0.0, 1.0], size=sel_modes.shape[0])
        if np.all(c == 0.0):
            c[0] = 1.0
        d = np.tensordot(c, sel_modes, axes=(0, 0))
        d /= max(float(np.sqrt(np.mean(np.sum(d[heavy_idx] ** 2, axis=1)))), 1e-12)
        directions.append(d)
        directions.append(-d)
    for _ in range(n_mixer):
        c = rng.uniform(-1.0, 1.0, size=sel_modes.shape[0])
        d = np.tensordot(c, sel_modes, axes=(0, 0))
        d /= max(float(np.sqrt(np.mean(np.sum(d[heavy_idx] ** 2, axis=1)))), 1e-12)
        directions.append(d)
        directions.append(-d)
    directions = directions[:n_conf]

    # 7. TRUE iterative ZIG-ZAG curvilinear flexing (parallelized across CPU cores)
    zag_tol_kj_mol_nm = 41.84  # 1.0 kcal/(mol*A)
    step_amp_nm = 0.08  # 0.8 A per zig step (2.4 A total for 3 steps)

    if len(directions) <= 8:
        conf_paths = _zigzag_worker(
            (
                str(fixed_pdb),
                pos0,
                directions,
                list(range(len(directions))),
                str(work_dir),
                n_zig_steps,
                step_amp_nm,
                zag_max_iter,
                zag_tol_kj_mol_nm,
                min(4, n_cpus),
            )
        )
    else:
        n_workers = min(8, n_cpus, len(directions))
        threads_per_worker = max(1, min(2, n_cpus // n_workers))
        chunks = []
        for w_i in range(n_workers):
            c_ids = list(range(w_i, len(directions), n_workers))
            if not c_ids:
                continue
            d_chunk = [directions[idx] for idx in c_ids]
            chunks.append(
                (
                    str(fixed_pdb),
                    pos0,
                    d_chunk,
                    c_ids,
                    str(work_dir),
                    n_zig_steps,
                    step_amp_nm,
                    zag_max_iter,
                    zag_tol_kj_mol_nm,
                    threads_per_worker,
                )
            )
        conf_paths = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res_paths in ex.map(_zigzag_worker, chunks):
                conf_paths.extend(res_paths)
        conf_paths.sort()

    # 8. Parallel pure-geometric MIT FPocket Pocket Score (HEADER 0) across conformers
    max_fp_workers = min(12, n_cpus)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_fp_workers) as ex:
        conf_scores = list(ex.map(_run_and_parse_fpocket, conf_paths))

    score_mat = (
        np.vstack(conf_scores) if conf_scores else np.zeros((1, n_res), dtype=np.float64)
    )
    gain = np.maximum(0.0, score_mat - score_apo[None, :])
    open_freq = np.mean(score_mat > (score_apo[None, :] + 0.05), axis=0)
    mean_gain = np.mean(gain, axis=0)
    scores = 0.4 * open_freq + 0.6 * mean_gain

    out_json.write_text(
        json.dumps(
            {
                "scores": [float(v) for v in scores],
                "score_apo": [float(v) for v in score_apo],
                "mean_gain": [float(v) for v in mean_gain],
                "open_freq": [float(v) for v in open_freq],
                "n_conformers": len(conf_paths),
                "n_atoms": n_atoms,
                "n_lanczos_modes": m_keep,
                "top_kappa_max": float(np.max(kappas[top_idx])) if top_idx.size else 0.0,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
'''


def _run_covib_r3_ca_anm_fallback(
    structure: CleanedStructure,
    *,
    n_conformers: int = 60,
    n_modes: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Automatic Cα ANM collective normal-mode random mixer flexing fallback for Tier R3.

    Zero side-chain reconstruction: flexes Cα coordinates along low-frequency
    collective ANM modes and measures transient local Cα cavity dilation
    (positive decrease in local 10 Å neighbor packing + increase in mean k-NN
    distance relative to the static apo Cα structure).
    """
    n = len(structure.residues)
    if n < 4:
        return np.zeros(n, dtype=np.float64)

    canon = canonicalize_se3_structure(structure)
    keys = [r.key for r in canon.residues]
    order, inv_order = canonical_permutation(keys)
    ca = np.asarray(canon.ca_coords[order], dtype=np.float64)

    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    mask = (dist2 > 1e-6) & (dist2 <= 15.0**2)
    H = np.zeros((3 * n, 3 * n), dtype=np.float64)
    ii, jj = np.where(mask)
    for i, j in zip(ii, jj):
        if j <= i:
            continue
        v = diff[i, j]
        block = -np.outer(v, v) / dist2[i, j]
        H[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = block
        H[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = block
        H[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] -= block
        H[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] -= block

    hi = min(6 + n_modes - 1, 3 * n - 1)
    if hi < 6:
        return np.zeros(n, dtype=np.float64)

    evals, evecs = eigh(H, subset_by_index=[6, hi])
    for m_i in range(evecs.shape[1]):
        col = evecs[:, m_i]
        nz = np.flatnonzero(np.abs(col) > 1e-8)
        if nz.size > 0 and col[int(nz[0])] < 0.0:
            evecs[:, m_i] = -col
    modes = evecs.T.reshape(-1, n, 3)
    weights = 1.0 / np.sqrt(np.maximum(evals, 1e-6))
    weights /= max(float(np.linalg.norm(weights)), 1e-12)

    d_apo = np.sqrt(np.maximum(dist2, 0.0))
    # Smooth Cα packing density (10 Å sigmoid) avoids discontinuous step jumps under 1e-15 FP noise
    off_diag = ~np.eye(n, dtype=bool)
    nbrs_apo = np.sum(np.where(off_diag, 1.0 / (1.0 + np.exp(np.clip((d_apo - 10.0) / 0.5, -40.0, 40.0))), 0.0), axis=1)
    k_nn = min(6, n - 1)
    knn_apo = np.mean(np.sort(d_apo, axis=1)[:, 1 : k_nn + 1], axis=1)

    rng = np.random.default_rng(seed)
    dilation_acc = np.zeros(n, dtype=np.float64)
    for _ in range(n_conformers):
        coeffs = rng.normal(size=modes.shape[0]) * weights
        disp = np.tensordot(coeffs, modes, axes=(0, 0))
        rms = float(np.sqrt(np.mean(np.sum(disp**2, axis=1))))
        amp = float(rng.uniform(1.5, 3.0))
        if rms > 1e-8:
            disp = disp * (amp / rms)
        ca_c = ca + disp
        diff_c = ca_c[:, None, :] - ca_c[None, :, :]
        d_c = np.sqrt(np.maximum(np.sum(diff_c * diff_c, axis=-1), 0.0))
        nbrs_c = np.sum(np.where(off_diag, 1.0 / (1.0 + np.exp(np.clip((d_c - 10.0) / 0.5, -40.0, 40.0))), 0.0), axis=1)
        knn_c = np.mean(np.sort(d_c, axis=1)[:, 1 : k_nn + 1], axis=1)
        packing_drop = np.maximum(0.0, (nbrs_apo - nbrs_c) / np.maximum(nbrs_apo, 1.0))
        knn_open = np.maximum(0.0, (knn_c - knn_apo) / np.maximum(knn_apo, 1.0))
        dilation_acc += 0.5 * packing_drop + 0.5 * knn_open

    scores_canon = dilation_acc / float(n_conformers)
    return scores_canon[inv_order]


class COVIBPaperFaithfulSolver:
    """CB3 Mandatory Seed #3: Paper-faithful open-source all-atom COVIB (Szalai et al. 2026).

    Computes ``M=150`` lowest non-trivial all-atom mass-weighted normal modes via
    matrix-free Lanczos central finite-difference Hessian-vector products in
    OpenMM (``amber14-all`` + ``implicit/obc2`` GB), selects the top 20 most
    collective modes by collectivity index ``kappa_m``, generates 100 conformers
    (25 trixer + 25 mixer +/- pairs) via iterative ZIG-ZAG curvilinear flexing
    (alternating displacement + OpenMM local minimization to gradient norm
    < 1 kcal/mol/A), and scores differential cryptic pocket opening with pure
    geometric MIT ``FPocket Pocket Score`` (``HEADER 0``, zero ML).
    """

    def __init__(
        self,
        *,
        n_conformers: int = 100,
        n_lanczos_modes: int = 150,
        n_modes: int = 20,
        n_zig_steps: int = 3,
        min_iterations: int = 20,
        cache_dir: Path | None = _DEFAULT_COVIB_CACHE_DIR,
        python_bin: Path | None = None,
        fpocket_bin: Path | None = None,
        timeout_sec: float = 900.0,
    ) -> None:
        self._n_conformers = int(n_conformers)
        self._n_lanczos_modes = int(n_lanczos_modes)
        self._n_modes = int(n_modes)
        self._n_zig_steps = int(n_zig_steps)
        self._min_iterations = int(min_iterations)
        self._cache_dir = cache_dir
        self._python_bin = python_bin
        self._fpocket_bin = fpocket_bin
        self._timeout_sec = float(timeout_sec)
        self.metadata = SolverMetadata(
            solver_name="covib_allatom_zigzag_fpocket",
            family="percolation_modes",
            paradigm="classical_physics",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            uses_external_ml=False,
            hyperparameters={
                "pipeline_provenance": "OpenMM_amber14all_OBC2_GB_Lanczos_HVP + ZIG_ZAG + FPocket_MIT_PocketScore",
                "force_field": "AMBER_amber14all_OBC2_GB",
                "uses_force_field": True,
                "emits_connectivity_matrix": False,
                "fpocket_score_field": "HEADER 0 - Pocket Score (Le Guilloux 2009 pure geometric)",
                "n_lanczos_modes": self._n_lanczos_modes,
                "n_collective_modes": self._n_modes,
                "n_conformers": self._n_conformers,
                "superposition": "25_trixer_plus_25_mixer_plus_minus_pairs",
                "n_zig_steps": self._n_zig_steps,
                "zig_step_A": 0.8,
                "zag_grad_tol_kcal_mol_A": 1.0,
                "zag_max_iterations": self._min_iterations,
                "r3_fallback": "ca_anm_mode_flexing_cavity_opening",
            },
            version="0.2.0",
        )

    def _cache_path(self, structure: CleanedStructure, seed: int) -> Path | None:
        if self._cache_dir is None:
            return None
        coord_hash = structure_coord_hash(structure)
        pdb_tag = (structure.pdb_id or "apo").lower()
        return (
            self._cache_dir
            / f"{pdb_tag}_{coord_hash}_s{seed}_m{self._n_lanczos_modes}_c{self._n_conformers}.json"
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
        n = len(structure.residues)
        keys = [r.key for r in structure.residues]

        if structure.resolution_tier == ResolutionTier.R3:
            scores = _run_covib_r3_ca_anm_fallback(
                structure,
                n_conformers=self._n_conformers,
                n_modes=self._n_modes,
                seed=seed,
            )
            scores = np.where(np.isfinite(scores), scores, 0.0)
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=keys,
                residue_scores=[float(v) for v in scores],
                connectivity_matrix=None,
                metadata=self.metadata,
                runtime_sec=time.perf_counter() - t0,
            )

        # Check deterministic SE(3)+permutation-invariant cache
        cpath = self._cache_path(structure, seed)
        if cpath is not None and cpath.exists():
            try:
                cached = json.loads(cpath.read_text(encoding="utf-8"))
                score_by_key = dict(zip(cached["residue_keys"], cached["scores"]))
                if len(score_by_key) == n and all(k in score_by_key for k in keys):
                    scores = np.asarray([float(score_by_key[k]) for k in keys], dtype=np.float64)
                    return SolverOutput(
                        target_id=structure.pdb_id,
                        residue_keys=keys,
                        residue_scores=[float(v) for v in scores],
                        connectivity_matrix=None,
                        metadata=self.metadata,
                        runtime_sec=time.perf_counter() - t0,
                    )
            except (OSError, KeyError, ValueError, TypeError):
                pass

        py_exe = self._python_bin if self._python_bin is not None else biophys_python_path()
        fp_exe = self._fpocket_bin if self._fpocket_bin is not None else resolve_tool("fpocket")

        canon = canonicalize_se3_structure(structure)
        with tempfile.TemporaryDirectory(prefix="covib_") as tmpdir:
            tmp = Path(tmpdir)
            worker_script = tmp / "covib_worker.py"
            worker_script.write_text(_COVIB_WORKER_SCRIPT, encoding="utf-8")
            pdb_path = tmp / "apo.pdb"
            res_map_path = tmp / "res_map.json"
            out_json = tmp / "covib_out.json"
            residue_map = write_cleaned_pdb(canon, pdb_path)
            res_map_path.write_text(json.dumps(residue_map), encoding="utf-8")

            proc = subprocess.run(
                [
                    str(py_exe),
                    str(worker_script),
                    str(pdb_path),
                    str(fp_exe),
                    str(self._n_conformers),
                    str(self._n_lanczos_modes),
                    str(self._n_modes),
                    str(self._n_zig_steps),
                    str(self._min_iterations),
                    str(seed),
                    str(tmp),
                    str(res_map_path),
                    str(out_json),
                ],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=self._timeout_sec,
                check=False,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(
                    f"COVIB worker failed (exit {proc.returncode}) on {structure.pdb_id}: "
                    f"{(proc.stderr or proc.stdout).strip()[:500]}"
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            scores = np.asarray(payload["scores"], dtype=np.float64)

        scores = np.where(np.isfinite(scores), scores, 0.0)
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(
                json.dumps(
                    {
                        "pdb_id": structure.pdb_id,
                        "seed": seed,
                        "n_lanczos_modes": self._n_lanczos_modes,
                        "n_conformers": self._n_conformers,
                        "residue_keys": keys,
                        "scores": [float(v) for v in scores],
                    }
                ),
                encoding="utf-8",
            )

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=keys,
            residue_scores=[float(v) for v in scores],
            connectivity_matrix=None,
            metadata=self.metadata,
            runtime_sec=time.perf_counter() - t0,
        )


# Backwards-compatible alias while downstream registry migrates to COVIBPaperFaithfulSolver
COVIBOpenSolver = COVIBPaperFaithfulSolver


__all__ = [
    "_DEFAULT_COVIB_CACHE_DIR",
    "COVIBOpenSolver",
    "COVIBPaperFaithfulSolver",
    "_run_covib_r3_ca_anm_fallback",
]
