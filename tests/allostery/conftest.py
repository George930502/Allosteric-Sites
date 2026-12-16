"""Shared pytest fixtures and helpers for ``tests/allostery/``."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery._shared import REPO_ROOT, apply_se3_permutation
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.models import ResidueInfo, ResolutionTier, format_residue_key


def _build_synthetic_structure(
    n_residues: int = 12,
    *,
    tier: ResolutionTier = ResolutionTier.R1,
    chain_id: str = "A",
    multichain: bool = False,
    with_icodes: bool = False,
) -> tuple[CleanedStructure, GraphBundle]:
    """Build a deterministic synthetic helical protein structure and ``GraphBundle``."""
    residues: list[ResidueInfo] = []
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    ca_list: list[np.ndarray] = []
    cb_list: list[np.ndarray] = []

    comps = ["ALA", "LEU", "VAL", "PHE", "GLU", "LYS", "ASP", "ARG", "SER", "THR", "TYR", "TRP"]
    for i in range(n_residues):
        theta = i * 1.75
        ch = chain_id
        if multichain and i >= max(1, n_residues // 2):
            ch = "B" if chain_id == "A" else f"{chain_id}-2"
        seq_id = (100 if (with_icodes and i in (0, 1)) else i + 10)
        icode = "A" if (with_icodes and i == 1) else ""

        ca = np.array([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * i], dtype=np.float64)
        cb = ca + np.array([1.2 * np.cos(theta), 1.2 * np.sin(theta), 0.2], dtype=np.float64)
        n_atom = ca + np.array([-0.7, 0.4, -0.5], dtype=np.float64)
        c_atom = ca + np.array([0.7, -0.4, 0.5], dtype=np.float64)
        o_atom = c_atom + np.array([0.0, 0.9, 0.3], dtype=np.float64)
        comp = comps[i % len(comps)]
        key = format_residue_key(ch, seq_id, icode)
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_id,
                ins_code=icode,
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(cb[0]), float(cb[1]), float(cb[2])),
                rsasa=0.4,
                ca_neighbors_10a=4,
            )
        )
        ca_list.append(ca)
        cb_list.append(cb)
        if tier == ResolutionTier.R3:
            heavy_atoms_by_idx.append([("CA", "C", ca)])
        else:
            heavy_atoms_by_idx.append(
                [
                    ("N", "N", n_atom),
                    ("CA", "C", ca),
                    ("C", "C", c_atom),
                    ("O", "O", o_atom),
                    ("CB", "C", cb),
                ]
            )

    ca_coords = np.vstack(ca_list)
    cb_coords = np.vstack(cb_list)
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_dmat = np.sqrt(np.sum(diff * diff, axis=-1))

    struct = CleanedStructure(
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=sorted({r.chain for r in residues}),
        method="X-RAY DIFFRACTION",
        resolution_A=1.8 if tier != ResolutionTier.R3 else 5.0,
        title="Synthetic test helix",
        resolution_tier=tier,
        b_factor_valid=tier != ResolutionTier.R3,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=cb_coords,
        rsasa_array=np.full(n_residues, 0.4, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n_residues, 4, dtype=np.int64),
        z_b_array=np.zeros(n_residues, dtype=np.float64),
        ca_dmat=ca_dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )
    return struct, build_structural_graph(struct)


def _build_two_chain_modified_structure(
    *,
    r3_ca_only: bool = False,
) -> tuple[CleanedStructure, GraphBundle]:
    """Create a deterministic two-chain structure including modified residues (MSE/TPO/SEC)."""
    specs = [
        ("B", 10, "", "ALA", np.array([0.0, 0.0, 0.0])),
        ("B", 11, "", "MSE", np.array([3.8, 0.4, 0.1])),
        ("A", 5, "", "SER", np.array([10.0, 2.0, -1.0])),
        ("A", 6, "", "TPO", np.array([13.6, 3.1, -0.4])),
        ("A", 7, "", "SEC", np.array([17.1, 1.9, 0.5])),
        ("A", 8, "", "GLY", np.array([20.5, 3.4, 1.2])),
    ]
    residues: list[ResidueInfo] = []
    heavy_atoms: list[list[tuple[str, str, np.ndarray]]] = []
    ca_coords = np.zeros((len(specs), 3), dtype=np.float64)

    for i, (ch, seq_id, icode, comp, ca) in enumerate(specs):
        key = format_residue_key(ch, seq_id, icode)
        ca_coords[i] = ca
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_id,
                ins_code=icode,
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                rsasa=0.5,
                ca_neighbors_10a=2,
                z_b=0.0,
            )
        )
        if r3_ca_only:
            heavy_atoms.append([("CA", "C", ca.copy())])
        else:
            heavy_atoms.append(
                [
                    ("N", "N", ca + np.array([-1.2, 0.8, 0.0])),
                    ("CA", "C", ca.copy()),
                    ("C", "C", ca + np.array([1.3, -0.7, 0.2])),
                    ("O", "O", ca + np.array([1.8, -1.7, 0.4])),
                ]
            )

    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    n = len(specs)
    struct = CleanedStructure(
        pdb_id="SYN2",
        cif_path="synthetic.cif",
        chains=["A", "B"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic two-chain protein",
        resolution_tier=ResolutionTier.R3 if r3_ca_only else ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="ok",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca_coords,
        cb_coords=ca_coords.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 2, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: idx for idx, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy_atoms,
    )
    return struct, build_structural_graph(struct)


def _build_synthetic_protein(
    n_res: int = 24,
    *,
    chain_break_at: int | None = None,
    multi_char_chain: bool = False,
    seed: int = 7,
) -> tuple[CleanedStructure, GraphBundle, list[str]]:
    """Build a deterministic 3D two-chain helical protein, ``GraphBundle``, and orthosteric keys."""
    rng = np.random.default_rng(seed)
    coords = np.zeros((n_res, 3), dtype=np.float64)
    for i in range(n_res):
        theta = 0.85 * i
        z_shift = 1.6 * i + (6.0 if (chain_break_at is not None and i >= chain_break_at) else 0.0)
        coords[i] = [
            4.2 * math.cos(theta) + 0.15 * float(rng.normal()),
            4.2 * math.sin(theta) + 0.15 * float(rng.normal()),
            z_shift,
        ]

    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues: list[ResidueInfo] = []
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    key_to_idx: dict[str, int] = {}

    comps = ["ALA", "ARG", "ASP", "PHE", "LEU", "GLU", "LYS", "TYR"]
    chain_a = "CH1" if multi_char_chain else "A"
    chain_b = "CH2" if multi_char_chain else "B"

    for i in range(n_res):
        ch = chain_a if i < (n_res - 4) else chain_b
        seq_id = (i + 1) if ch == chain_a else (i - (n_res - 4) + 1)
        if chain_break_at is not None and ch == chain_a and i >= chain_break_at:
            seq_id += 5
        key = format_residue_key(ch, seq_id, "")
        key_to_idx[key] = i
        ca = coords[i]
        cb = ca + np.array([0.8, -0.5, 0.3], dtype=np.float64)
        comp = comps[i % len(comps)]
        residues.append(
            ResidueInfo(
                key=key,
                chain=ch,
                auth_seq_id=seq_id,
                ins_code="",
                comp=comp,
                ca_xyz=(float(ca[0]), float(ca[1]), float(ca[2])),
                cb_or_centroid_xyz=(float(cb[0]), float(cb[1]), float(cb[2])),
                ca_b=25.0 + float(i),
                z_b=0.1 * float(i - n_res / 2),
                rsasa=0.35,
                ca_neighbors_10a=int(np.sum((dmat[i] > 0.0) & (dmat[i] <= 10.0))),
            )
        )
        heavy_atoms_by_idx.append(
            [
                ("N", "N", ca + np.array([-0.9, 0.2, 0.0], dtype=np.float64)),
                ("CA", "C", ca.copy()),
                ("C", "C", ca + np.array([0.9, 0.1, 0.2], dtype=np.float64)),
                ("O", "O", ca + np.array([1.2, 0.9, 0.2], dtype=np.float64)),
                ("CB", "C", cb.copy()),
            ]
        )

    struct = CleanedStructure(
        pdb_id="SYN1",
        cif_path="synthetic.cif",
        chains=[chain_a, chain_b],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="SYNTHETIC TEST PROTEIN",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=True,
        b_factor_reason="synthetic",
        stripped_het_counts={"HOH": 10},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords + np.array([0.8, -0.5, 0.3], dtype=np.float64),
        rsasa_array=np.full(n_res, 0.35, dtype=np.float64),
        ca_neighbors_10a_array=np.array([r.ca_neighbors_10a for r in residues], dtype=np.int64),
        z_b_array=np.array([r.z_b for r in residues], dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx=key_to_idx,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )
    graph = build_structural_graph(struct, beta=1.0)
    ortho_keys = [residues[1].key, residues[2].key, residues[3].key]
    return struct, graph, ortho_keys


def _se3_permute_with_graph(
    structure: CleanedStructure,
    graph: GraphBundle | None = None,
    *,
    seed: int = 42,
) -> tuple[CleanedStructure, GraphBundle, np.ndarray]:
    """Apply SE(3) + residue permutation and return ``(xform_struct, xform_graph, inv_perm)``."""
    xform_struct, perm, inv_perm = apply_se3_permutation(structure, seed=seed)
    if graph is not None:
        xform_graph = GraphBundle(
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
    else:
        xform_graph = build_structural_graph(xform_struct)
    return xform_struct, xform_graph, inv_perm


def _assert_se3_invariance(
    solver: Any,
    struct: CleanedStructure,
    graph: GraphBundle,
    ortho_keys: list[str] | None = None,
    *,
    seed: int = 42,
    atol: float = 1e-6,
) -> np.ndarray:
    """Assert finite non-constant predictions and ``<= atol`` SE(3)+permutation drift."""
    ortho = ortho_keys or []
    out_orig = solver.solve(struct, graph, ortho, seed=seed)
    orig = np.asarray(out_orig.residue_scores, dtype=np.float64)
    assert orig.shape == (len(struct.residues),)
    assert np.all(np.isfinite(orig))
    assert float(np.std(orig)) > 0.0

    struct_p, graph_p, inv_perm = _se3_permute_with_graph(struct, graph, seed=seed)
    out_perm = solver.solve(struct_p, graph_p, ortho, seed=seed)
    realigned = np.asarray(out_perm.residue_scores, dtype=np.float64)[inv_perm]
    drift = float(np.max(np.abs(orig - realigned)))
    assert drift <= atol, f"{solver.metadata.solver_name} SE(3)+perm drift={drift:.3e} > {atol}"
    return orig


def _load_canonical_reference_r1() -> tuple[CleanedStructure, GraphBundle, list[str]]:
    """Load the smallest compact R1 monomer from ``data/benchmarks/structures/`` via ``tier1_dev.json``."""
    manifest_path = REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json"
    if not manifest_path.exists():
        pytest.skip("tier1_dev.json manifest not found")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidates = [
        entry
        for entry in manifest["entries"]
        if (REPO_ROOT / entry["apo_cif_path"]).exists()
        and (entry.get("apo_resolution_A") or 99.0) <= 2.5
        and len(entry.get("apo_chains", [])) == 1
        and entry.get("archetype") == "compact_globular"
    ]
    if not candidates:
        pytest.skip("Benchmark R1 structures not fetched under data/benchmarks/structures/")
    entry = min(candidates, key=lambda e: int(e.get("n_residues_apo") or 9999))
    cif_path = Path(REPO_ROOT / entry["apo_cif_path"])
    struct = load_and_clean_structure(cif_path, chains=entry["apo_chains"])
    graph = build_structural_graph(struct, beta=1.0)
    return struct, graph, list(entry["orthosteric_residues"])


@pytest.fixture
def make_synthetic_structure() -> Callable[..., tuple[CleanedStructure, GraphBundle]]:
    return _build_synthetic_structure


@pytest.fixture
def make_two_chain_structure() -> Callable[..., tuple[CleanedStructure, GraphBundle]]:
    return _build_two_chain_modified_structure


@pytest.fixture
def make_synthetic_protein() -> Callable[..., tuple[CleanedStructure, GraphBundle, list[str]]]:
    return _build_synthetic_protein


@pytest.fixture
def se3_permute() -> Callable[..., tuple[CleanedStructure, GraphBundle, np.ndarray]]:
    return _se3_permute_with_graph


@pytest.fixture
def assert_se3_invariance() -> Callable[..., np.ndarray]:
    return _assert_se3_invariance


@pytest.fixture(scope="session")
def reference_structure_r1() -> tuple[CleanedStructure, GraphBundle, list[str]]:
    """Session-cached canonical R1 reference structure from ``data/benchmarks/structures/``."""
    return _load_canonical_reference_r1()
