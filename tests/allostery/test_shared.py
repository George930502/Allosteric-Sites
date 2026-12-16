"""Unit tests mirroring ``src/allostery/_shared.py`` 1-to-1."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery import _shared
from allostery._shared import (
    DEFAULT_SOLVER_TIMEOUT_SEC,
    PRODY_COMPAT_SHIM,
    PRODY_EIGH_SHIM,
    RNUM_ICODE_RE,
    apply_se3_permutation,
    build_pdb_residue_lookup,
    canonical_permutation,
    canonical_residue_order,
    canonicalize_se3_structure,
    degrade_structure_to_r3,
    is_ca_only_structure,
    make_docker_container_name,
    parse_fpocket_pocket_atom_residues,
    remap_pdb_chain_ids,
    resolve_orthosteric_indices,
    resolve_remote_config,
    resolve_solver_timeout_sec,
    run_docker_worker,
    run_fpocket,
    structure_coord_hash,
    tools_root,
    write_cleaned_pdb,
    write_sequential_cleaned_pdb,
)
from evalpipe.hygiene import CleanedStructure, GraphBundle, build_structural_graph
from evalpipe.models import ResidueInfo, ResolutionTier


def test_resolve_remote_config_and_tools_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("ALLOSTERY_TOOLS_DIR", raising=False)
    monkeypatch.delenv("ALLOSTERY_REMOTE_HOST", raising=False)
    monkeypatch.delenv("ALLOSTERY_REMOTE_ROOT", raising=False)

    cfg_default = resolve_remote_config()
    assert cfg_default.host is None
    assert cfg_default.root == tools_root()
    assert cfg_default.root.is_absolute()

    custom_tools = tmp_path / "custom_tools"
    monkeypatch.setenv("ALLOSTERY_TOOLS_DIR", str(custom_tools))
    assert tools_root() == custom_tools
    assert resolve_remote_config().root == custom_tools

    custom_remote = tmp_path / "remote_root"
    monkeypatch.setenv("ALLOSTERY_REMOTE_HOST", "gpu-node.example")
    monkeypatch.setenv("ALLOSTERY_REMOTE_ROOT", str(custom_remote))
    cfg_custom = resolve_remote_config()
    assert cfg_custom.host == "gpu-node.example"
    assert cfg_custom.root == custom_remote


def test_resolve_solver_timeout_sec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVALPIPE_SOLVER_TIMEOUT_SEC", raising=False)
    assert resolve_solver_timeout_sec() == pytest.approx(DEFAULT_SOLVER_TIMEOUT_SEC)
    assert resolve_solver_timeout_sec() == pytest.approx(7200.0)

    monkeypatch.setenv("EVALPIPE_SOLVER_TIMEOUT_SEC", "1800")
    assert resolve_solver_timeout_sec() == pytest.approx(1800.0)
    assert resolve_solver_timeout_sec(45.0) == pytest.approx(45.0)

    monkeypatch.setenv("EVALPIPE_SOLVER_TIMEOUT_SEC", "not-a-number")
    assert resolve_solver_timeout_sec() == pytest.approx(7200.0)

    with pytest.raises(ValueError, match="positive finite"):
        resolve_solver_timeout_sec(-5.0)


def test_ordering_r3_predicate_and_regex(
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    order, inv = canonical_permutation(["B:2", "A:10", "A:2"])
    assert order.tolist() == [1, 2, 0]
    assert inv.tolist() == [2, 0, 1]

    r1_struct, _ = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R1)
    r3_struct, _ = make_synthetic_structure(n_residues=6, tier=ResolutionTier.R3)
    assert is_ca_only_structure(r1_struct) is False
    assert is_ca_only_structure(r3_struct) is True
    assert canonical_residue_order(r1_struct) == list(range(6))
    assert resolve_orthosteric_indices(r1_struct, ["A:12", "A:10", "A:12", "MISSING"]) == [0, 2]

    m = RNUM_ICODE_RE.match("-12B")
    assert m is not None and m.groups() == ("-12", "B")
    assert RNUM_ICODE_RE.match("bad") is None


def test_unified_pdb_writer_modes_and_lookup(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(
        n_residues=6, tier=ResolutionTier.R1, chain_id="CH1", multichain=True, with_icodes=True
    )

    # 1. Default canonical mode
    pdb_default = tmp_path / "default.pdb"
    rmap = write_cleaned_pdb(struct, pdb_default)
    assert len(rmap) == 6
    lookup = build_pdb_residue_lookup(rmap)
    assert len(lookup) == 6
    text = pdb_default.read_text(encoding="utf-8")
    assert "HETATM" not in text
    assert "TER" in text

    # 2. Sequential collision-free mode
    pdb_seq = tmp_path / "seq.pdb"
    rmap_seq = write_sequential_cleaned_pdb(struct, pdb_seq, ter_on_breaks=False)
    assert all(entry["icode"] == "" for entry in rmap_seq)
    assert len({(entry["pdb_chain"], entry["resseq"]) for entry in rmap_seq}) == 6

    # 3. Raw order mode + chain filter with forced chain ID
    pdb_ch = tmp_path / "single_chain.pdb"
    rmap_ch = write_cleaned_pdb(
        struct,
        pdb_ch,
        sequential_resseq=True,
        chain_filter="CH1",
        force_chain_id="A",
        ter_on_breaks=False,
        ter_on_chain_switch=False,
    )
    assert len(rmap_ch) == 3
    assert all(entry["pdb_chain"] == "A" for entry in rmap_ch)
    assert [entry["resseq"] for entry in rmap_ch] == [1, 2, 3]

    # Deterministic multi-char chain remapping
    cmap = remap_pdb_chain_ids(["CH2", "A", "CH1"])
    assert cmap["A"] == "A"
    assert len(set(cmap.values())) == 3


def test_canonicalize_se3_c4_degenerate_pca_and_hash(
    tmp_path: Path,
    make_synthetic_structure: Callable[..., tuple[CleanedStructure, GraphBundle]],
) -> None:
    struct, _ = make_synthetic_structure(n_residues=10, chain_id="AAA")
    xform, _, _ = apply_se3_permutation(struct, seed=77)
    assert structure_coord_hash(struct) == structure_coord_hash(xform)

    p1 = tmp_path / "p1.pdb"
    p2 = tmp_path / "p2.pdb"
    write_cleaned_pdb(canonicalize_se3_structure(struct), p1)
    write_cleaned_pdb(canonicalize_se3_structure(xform), p2)
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")

    # C4-symmetric homotetramer with degenerate PCA eigenvalues
    rng = np.random.default_rng(7)
    mono = rng.normal(scale=6.0, size=(20, 3)) + np.array([15.0, 0.0, 0.0])
    coords: list[np.ndarray] = []
    residues: list[ResidueInfo] = []
    chains = ["A", "B", "C", "D"]
    for c_i, ch in enumerate(chains):
        ang = c_i * np.pi / 2.0
        rot_z = np.array(
            [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]]
        )
        for r_i, pt in enumerate(mono @ rot_z.T):
            coords.append(pt)
            residues.append(
                ResidueInfo(
                    key=f"{ch}:{r_i + 1}",
                    chain=ch,
                    auth_seq_id=r_i + 1,
                    ins_code="",
                    comp="ALA",
                    ca_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    cb_or_centroid_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
                    rsasa=0.5,
                    ca_neighbors_10a=5,
                )
            )
    ca = np.asarray(coords, dtype=np.float64)
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    c4_struct = CleanedStructure(
        pdb_id="SYN_C4",
        cif_path="syn_c4.cif",
        chains=chains,
        method="X-RAY DIFFRACTION",
        resolution_A=2.0,
        title="Synthetic C4 homotetramer",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=ca.copy(),
        rsasa_array=np.full(len(residues), 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(len(residues), 5, dtype=np.int64),
        z_b_array=np.zeros(len(residues), dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", ca[i])] for i in range(len(residues))],
    )
    _ = build_structural_graph(c4_struct)
    rot_struct, _, inv_perm = apply_se3_permutation(c4_struct, seed=42)
    c0 = canonicalize_se3_structure(c4_struct)
    c1 = canonicalize_se3_structure(rot_struct)
    assert float(np.max(np.abs(c1.ca_coords[inv_perm] - c0.ca_coords))) <= 1e-10

    r3_s, r3_g = degrade_structure_to_r3(struct)
    assert r3_s.resolution_tier == ResolutionTier.R3
    assert r3_g.n_residues == len(struct.residues)


def test_prody_shims_fpocket_and_docker_helpers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert "_compat_eigh" in PRODY_EIGH_SHIM
    assert "buildKirchhoff" in PRODY_COMPAT_SHIM

    pdb_path = tmp_path / "demo.pdb"
    pdb_path.write_text("END\n", encoding="utf-8")

    def _fake_fp_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs["cwd"] == str(tmp_path)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_fp_run)
    out_dir = run_fpocket(pdb_path, fpocket_bin=tmp_path / "fpocket")
    assert out_dir == tmp_path / "demo_out"

    lookup = {("A", 10, ""): 0, ("A", 11, ""): 1}
    pocket_text = (
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  LEU A  11       1.000   0.000   0.000  1.00  0.00           C\n"
    )
    assert parse_fpocket_pocket_atom_residues(pocket_text, lookup) == [0, 1]

    cname = make_docker_container_name("DeepPocket_v1")
    assert cname.startswith("evalpipe-deeppocket-v1-")

    recorded: list[list[str]] = []

    def _fake_docker_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(_shared.subprocess, "run", _fake_docker_run)
    with pytest.raises(subprocess.TimeoutExpired):
        run_docker_worker(
            solver_slug="demo",
            docker_image="demo:latest",
            work_dir=tmp_path,
            mounts=[],
            container_args=["python", "/work/run.py"],
        )
    assert len(recorded) == 2
    assert recorded[1][:3] == ["/usr/bin/docker", "rm", "-f"]
