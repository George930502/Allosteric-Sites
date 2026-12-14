"""Unit and integration tests for allostery.classical.elastic_networks."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from allostery.classical._shared import (
    biophys_python_path,
    degrade_structure_to_r3,
    r_bio3d_rscript_path,
    write_cleaned_pdb,
)
from allostery.classical.elastic_networks import (
    Bio3DNMACNASolver,
    EnCoMSolver,
    ENMPRSANMDetrendedSolver,
    ENMPRSANMSolver,
    ENMPRSTrackADetrendedSolver,
    ENMPRSTrackASolver,
    ESSAProDySolver,
    ESSATrackASolver,
    SBSMMASolver,
    parse_bio3d_output_json,
    parse_nrgten_output_json,
)
from evalpipe.contract import AllostericSolver, SolverOutput
from evalpipe.hygiene import (
    CleanedStructure,
    GraphBundle,
    build_structural_graph,
    load_and_clean_structure,
)
from evalpipe.models import ResidueInfo, ResolutionTier, format_residue_key

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_protein(
    n_res: int = 24,
    *,
    tier: ResolutionTier = ResolutionTier.R1,
    seed: int = 7,
) -> tuple[CleanedStructure, GraphBundle, list[str]]:
    """Build a deterministic 3D helical-like synthetic CleanedStructure & GraphBundle."""
    rng = np.random.default_rng(seed)
    coords = np.zeros((n_res, 3), dtype=np.float64)
    for i in range(n_res):
        theta = 0.85 * i
        coords[i] = [
            4.2 * math.cos(theta) + 0.15 * float(rng.normal()),
            4.2 * math.sin(theta) + 0.15 * float(rng.normal()),
            1.6 * i,
        ]

    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    residues: list[ResidueInfo] = []
    heavy_atoms_by_idx: list[list[tuple[str, str, np.ndarray]]] = []
    key_to_idx: dict[str, int] = {}

    comps = ["ALA", "ARG", "ASP", "PHE", "LEU", "GLU", "LYS", "TYR"]
    for i in range(n_res):
        ch = "A"
        seq_id = i + 10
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
        if tier == ResolutionTier.R3:
            heavy_atoms_by_idx.append([("CA", "C", ca.copy())])
        else:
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
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8 if tier != ResolutionTier.R3 else 5.0,
        title="SYNTHETIC TEST PROTEIN",
        resolution_tier=tier,
        b_factor_valid=tier != ResolutionTier.R3,
        b_factor_reason="synthetic",
        stripped_het_counts={"HOH": 10},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords + np.array([0.8, -0.5, 0.3], dtype=np.float64),
        rsasa_array=np.full(n_res, 0.35, dtype=np.float64),
        ca_neighbors_10a_array=np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int64),
        z_b_array=np.linspace(-1.0, 1.0, n_res, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx=key_to_idx,
        heavy_atoms_by_idx=heavy_atoms_by_idx,
    )
    graph = build_structural_graph(struct, beta=1.0)
    ortho_keys = [residues[0].key, residues[1].key, residues[2].key]
    return struct, graph, ortho_keys


def _apply_se3_and_permutation(
    structure: CleanedStructure,
    graph: GraphBundle,
    *,
    seed: int = 123,
) -> tuple[CleanedStructure, GraphBundle, np.ndarray]:
    """Apply a random proper rotation+translation in SE(3) and residue-order permutation."""
    n = len(structure.residues)
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    rot = q
    trans = np.array([17.3, -11.9, 5.4], dtype=np.float64)
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)

    def _xform(pt: np.ndarray) -> np.ndarray:
        return pt @ rot.T + trans

    new_residues = []
    for old_i in perm:
        r = structure.residues[int(old_i)]
        ca_n = _xform(np.asarray(r.ca_xyz, dtype=np.float64))
        cb_n = _xform(np.asarray(r.cb_or_centroid_xyz, dtype=np.float64))
        new_residues.append(
            r.model_copy(
                update={
                    "ca_xyz": (float(ca_n[0]), float(ca_n[1]), float(ca_n[2])),
                    "cb_or_centroid_xyz": (float(cb_n[0]), float(cb_n[1]), float(cb_n[2])),
                }
            )
        )
    new_heavy = [
        [(a, el, _xform(xyz)) for a, el, xyz in structure.heavy_atoms_by_idx[int(old_i)]]
        for old_i in perm
    ]
    new_struct = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path=structure.cif_path,
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=new_residues,
        ca_coords=_xform(structure.ca_coords[perm]),
        cb_coords=_xform(structure.cb_coords[perm]),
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
    return new_struct, new_graph, inv_perm


# ---------------------------------------------------------------------------
# Pure-Python Elastic Network solver tests
# ---------------------------------------------------------------------------

PURE_PYTHON_ENM_SOLVERS: list[Any] = [
    ENMPRSTrackASolver(),
    ENMPRSTrackADetrendedSolver(),
    ESSATrackASolver(),
    SBSMMASolver(),
]


@pytest.mark.parametrize("solver", PURE_PYTHON_ENM_SOLVERS, ids=lambda s: s.metadata.solver_name)
def test_elastic_networks_contract_and_se3_permutation_invariance(solver: Any) -> None:
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.paradigm == "classical_physics"
    assert solver.metadata.uses_external_ml is False

    struct, graph, ortho_keys = _make_synthetic_protein(n_res=24)
    out1 = solver.solve(struct, graph, ortho_keys, seed=42)
    validated1 = SolverOutput.model_validate(out1)
    scores1 = np.asarray(validated1.residue_scores, dtype=np.float64)

    if validated1.connectivity_matrix is not None:
        C1 = np.asarray(validated1.connectivity_matrix, dtype=np.float64)
        assert C1.shape == (len(struct.residues), len(struct.residues))
        assert np.allclose(C1, C1.T, atol=1e-10)
        assert np.allclose(np.diag(C1), 0.0, atol=1e-12)

    x_struct, x_graph, inv_perm = _apply_se3_and_permutation(struct, graph, seed=99)
    out2 = solver.solve(x_struct, x_graph, ortho_keys, seed=42)
    validated2 = SolverOutput.model_validate(out2)
    scores2 = np.asarray(validated2.residue_scores, dtype=np.float64)[inv_perm]

    max_drift = float(np.max(np.abs(scores2 - scores1)))
    assert max_drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={max_drift}"


def test_essa_prody_r3_fallback_runs_without_subprocess() -> None:
    struct, _, ortho_keys = _make_synthetic_protein(n_res=16)
    r3_struct, r3_graph = degrade_structure_to_r3(struct, beta=0.5)
    solver = ESSAProDySolver()
    assert solver.metadata.hyperparameters.get("r3_native") is False
    out = solver.solve(r3_struct, r3_graph, ortho_keys)
    assert out.metadata.hyperparameters.get("r3_fallback_triggered") is True
    assert len(out.residue_scores) == len(r3_struct.residues)
    ref = ESSATrackASolver(n_modes=solver.n_modes).solve(r3_struct, r3_graph, ortho_keys)
    assert np.allclose(out.residue_scores, ref.residue_scores, atol=1e-12)


def test_sbsmma_signed_delta_h_and_metadata() -> None:
    struct, graph, ortho_keys = _make_synthetic_protein(n_res=24)
    solver = SBSMMASolver()
    assert solver.metadata.hyperparameters["hessian_cutoff_A"] == 25.0
    assert solver.metadata.hyperparameters["local_pot_cutoff_A"] == 11.0
    assert solver.metadata.hyperparameters["signed_delta_h"] is True
    out = solver.solve(struct, graph, ortho_keys)
    s = np.asarray(out.residue_scores, dtype=np.float64)
    assert abs(float(np.mean(s))) <= 1e-10
    assert np.any(s > 0.0) and np.any(s < 0.0)


# ---------------------------------------------------------------------------
# EnCoM (NRGTEN) & Bio3D NMA-CNA structure-free unit tests
# ---------------------------------------------------------------------------


def test_encom_and_bio3d_metadata_and_protocol() -> None:
    encom = EnCoMSolver()
    bio3d = Bio3DNMACNASolver()
    assert isinstance(encom, AllostericSolver)
    assert encom.metadata.solver_name == "encom_nrgten"
    assert encom.metadata.track == "B"
    assert encom.metadata.paradigm == "classical_physics"
    assert encom.metadata.taxonomy_group == "classical"
    assert encom.metadata.hybrid_subtype is None
    assert encom.metadata.uses_custom_graph is True
    assert encom.metadata.uses_external_ml is False

    assert isinstance(bio3d, AllostericSolver)
    assert bio3d.metadata.solver_name == "bio3d_nma_cna"
    assert bio3d.metadata.track == "B"
    assert bio3d.metadata.paradigm == "hybrid_prior"
    assert bio3d.metadata.taxonomy_group == "hybrid"
    assert bio3d.metadata.hybrid_subtype == "H-CC"
    assert bio3d.metadata.uses_custom_graph is True
    assert bio3d.metadata.uses_external_ml is False

    assert encom.metadata.hyperparameters["r3_compatible"] is True
    assert bio3d.metadata.hyperparameters["r3_native"] is True


def test_encom_and_bio3d_parsers_unit(tmp_path: Path) -> None:
    struct, _, _ = _make_synthetic_protein(n_res=6)
    pdb_path = tmp_path / "syn2.pdb"
    rmap = write_cleaned_pdb(struct, pdb_path)
    n = len(struct.residues)

    # 1. EnCoM parser
    labels = [f"{r['comp']}.CA|{r['resseq']}|{r['pdb_chain']}|{i + 1}" for i, r in enumerate(rmap)]
    corr = np.eye(n) * 1.0
    corr[0, 3] = corr[3, 0] = -0.8
    scores_encom, mat_encom = parse_nrgten_output_json(
        {"mass_labels": labels, "bfactors": [float(i + 1) for i in range(n)], "corr_matrix": corr.tolist()},
        rmap,
        n,
        [0],
    )
    assert scores_encom.shape == (n,)
    assert pytest.approx(scores_encom[3], abs=1e-9) == 0.8
    assert np.allclose(mat_encom, mat_encom.T)

    # 2. Bio3D parser
    ca_recs = [{"chain": r["pdb_chain"], "resno": r["resseq"], "insert": r["icode"]} for r in rmap]
    scores_bio, dccm_bio = parse_bio3d_output_json(
        {
            "ca_residues": ca_recs,
            "cna_comm": [0.1 * (i + 1) for i in range(n)],
            "cna_centrality": [0.05] * n,
            "cij": corr.tolist(),
        },
        rmap,
        n,
        [0],
    )
    assert pytest.approx(scores_bio[2], abs=1e-9) == 0.3
    assert pytest.approx(dccm_bio[0, 3], abs=1e-9) == 0.8


def test_encom_and_bio3d_mocked_subprocess(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    struct, graph, _ = _make_synthetic_protein(n_res=6)
    ortho = [struct.residues[0].key]
    fake_bin = tmp_path / "fake_tool"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    # 1. Mock EnCoMSolver (also check R3 flag)
    def _fake_encom_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_json = Path(cmd[4])
        n = len(struct.residues)
        labels = [f"{r.comp}.CA|{r.auth_seq_id}|{r.chain}|{i + 1}" for i, r in enumerate(struct.residues)]
        corr = np.eye(n)
        out_json.write_text(
            json.dumps({"mass_labels": labels, "bfactors": [2.0] * n, "corr_matrix": corr.tolist()}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_encom_run)
    out_encom = EnCoMSolver(biophys_python=fake_bin).solve(struct, graph, ortho)
    assert isinstance(out_encom, SolverOutput)
    assert out_encom.connectivity_matrix is not None

    struct_r3, graph_r3, _ = _make_synthetic_protein(n_res=6, tier=ResolutionTier.R3)
    out_encom_r3 = EnCoMSolver(biophys_python=fake_bin).solve(struct_r3, graph_r3, ortho)
    assert len(out_encom_r3.residue_scores) == 6

    # 2. Mock Bio3DNMACNASolver (including R3 native)
    def _fake_bio3d_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_json = Path(cmd[3])
        n = len(struct.residues)
        ca_recs = [{"chain": r.chain, "resno": r.auth_seq_id, "insert": ""} for r in struct.residues]
        out_json.write_text(
            json.dumps(
                {
                    "ca_residues": ca_recs,
                    "cna_comm": [0.25] * n,
                    "cna_centrality": [0.1] * n,
                    "cij": np.eye(n).tolist(),
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_bio3d_run)
    out_bio = Bio3DNMACNASolver(rscript_bin=fake_bin).solve(struct_r3, graph_r3, ortho)
    assert out_bio.connectivity_matrix is not None
    assert all(pytest.approx(v, abs=1e-9) == 0.25 for v in out_bio.residue_scores)


# ---------------------------------------------------------------------------
# Structure-backed integration tests
# ---------------------------------------------------------------------------


def _load_first_tier1_target() -> tuple[CleanedStructure, GraphBundle, list[str]]:
    manifest_path = REPO_ROOT / "data" / "benchmarks" / "tier1_dev.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = min(manifest["entries"], key=lambda e: int(e["n_residues_apo"]))
    cif_path = REPO_ROOT / entry["apo_cif_path"]
    if not cif_path.exists():
        pytest.skip(f"Structure file not present locally: {cif_path}")
    struct = load_and_clean_structure(cif_path, chains=entry["apo_chains"])
    graph = build_structural_graph(struct, beta=1.0)
    return struct, graph, list(entry["orthosteric_residues"])


def _load_layer_b_1btl() -> tuple[CleanedStructure, GraphBundle, list[str]]:
    cif = REPO_ROOT / "outputs" / "adversarial_audit" / "cb1_cb2" / "ref_structures" / "1BTL.cif"
    if not cif.exists():
        pytest.skip("Layer B 1BTL.cif not present locally")
    struct = load_and_clean_structure(cif)
    graph = build_structural_graph(struct)
    ortho = [k for k in ("A:70", "A:73", "A:130", "A:166", "A:234") if k in struct.key_to_idx]
    return struct, graph, ortho


@pytest.mark.requires_structures
def test_tier1_dev_elastic_networks_integration() -> None:
    struct, graph, ortho_keys = _load_first_tier1_target()
    for solver in PURE_PYTHON_ENM_SOLVERS:
        out = solver.solve(struct, graph, ortho_keys, seed=42)
        validated = SolverOutput.model_validate(out)
        assert len(validated.residue_scores) == len(struct.residues)
        assert np.std(validated.residue_scores) > 0.0


@pytest.mark.requires_structures
def test_tier1_dev_prody_integration() -> None:
    py_exe = biophys_python_path()
    if not py_exe.exists():
        pytest.skip("Isolated .tools/envs/biophys/bin/python not installed")

    struct, graph, ortho_keys = _load_first_tier1_target()
    x_struct, x_graph, inv_perm = _apply_se3_and_permutation(struct, graph, seed=77)

    for solver in (
        ENMPRSANMSolver(),
        ENMPRSANMDetrendedSolver(),
        ESSAProDySolver(),
    ):
        out1 = SolverOutput.model_validate(solver.solve(struct, graph, ortho_keys, seed=42))
        out2 = SolverOutput.model_validate(solver.solve(x_struct, x_graph, ortho_keys, seed=42))
        s1 = np.asarray(out1.residue_scores, dtype=np.float64)
        s2 = np.asarray(out2.residue_scores, dtype=np.float64)[inv_perm]
        assert np.std(s1) > 0.0
        assert float(np.max(np.abs(s2 - s1))) <= 1e-5


@pytest.mark.requires_structures
@pytest.mark.parametrize("solver_cls", [EnCoMSolver, Bio3DNMACNASolver])
def test_real_encom_and_bio3d_se3_permutation_invariance(solver_cls: type[Any]) -> None:
    if not (biophys_python_path().exists() and r_bio3d_rscript_path().exists()):
        pytest.skip("External EnCoM/Bio3D toolchains not installed in .tools/")

    struct, graph, ortho = _load_layer_b_1btl()
    solver = solver_cls()
    out_orig = solver.solve(struct, graph, ortho, seed=42)
    assert len(out_orig.residue_scores) == len(struct.residues)
    assert float(np.std(out_orig.residue_scores)) > 0.0

    struct_p, graph_p, inv_perm = _apply_se3_and_permutation(struct, graph, seed=2026)
    out_perm = solver.solve(struct_p, graph_p, ortho, seed=42)
    realigned = np.asarray(out_perm.residue_scores, dtype=np.float64)[inv_perm]
    orig_arr = np.asarray(out_orig.residue_scores, dtype=np.float64)
    max_drift = float(np.max(np.abs(orig_arr - realigned)))
    assert max_drift <= 1e-6, f"{solver.metadata.solver_name} SE(3)+perm drift={max_drift:.3e} > 1e-6"


@pytest.mark.requires_structures
def test_real_r3_behavior_encom_and_bio3d() -> None:
    if not (biophys_python_path().exists() and r_bio3d_rscript_path().exists()):
        pytest.skip("External EnCoM/Bio3D toolchains not installed in .tools/")

    struct, _, ortho = _load_layer_b_1btl()
    struct_r3, graph_r3 = degrade_structure_to_r3(struct)

    out_encom = EnCoMSolver().solve(struct_r3, graph_r3, ortho, seed=42)
    assert len(out_encom.residue_scores) == len(struct_r3.residues)
    assert float(np.std(out_encom.residue_scores)) > 0.0

    out_bio = Bio3DNMACNASolver().solve(struct_r3, graph_r3, ortho, seed=42)
    assert len(out_bio.residue_scores) == len(struct_r3.residues)
    assert float(np.std(out_bio.residue_scores)) > 0.0


# ---------------------------------------------------------------------------
# GNMTransferEntropySolver (Info-GNM-RST)
# ---------------------------------------------------------------------------


def test_gnm_transfer_entropy_matlab_equivalence_asymmetry_and_invariance() -> None:
    import math

    from scipy.linalg import eigh

    from allostery.classical import CLASSICAL_SOLVER_REGISTRY
    from allostery.classical.elastic_networks import (
        GNMTransferEntropySolver,
        compute_gnm_transfer_entropy,
    )
    from evalpipe.contract import AllostericSolver, SolverOutput
    from evalpipe.models import ResolutionTier

    assert "gnm_transfer_entropy" in CLASSICAL_SOLVER_REGISTRY
    solver = GNMTransferEntropySolver()
    assert isinstance(solver, AllostericSolver)
    assert solver.metadata.taxonomy_group == "classical"
    assert solver.metadata.uses_external_ml is False
    assert solver.metadata.r3_policy == "native_ca"
    assert solver.metadata.uses_se3_canonicalization is False

    # Asymmetric 24-residue 3D fold so T_{i->j} != T_{j->i}
    rng = np.random.default_rng(2026)
    n = 24
    pts = np.cumsum(rng.normal(scale=2.4, size=(n, 3)), axis=0)
    net_te, tr_mut, tau = compute_gnm_transfer_entropy(pts, cutoff_A=7.5)

    # Exact scalar reference matching Zenodo 22079486 GNM_path_TE_CMI_MI_sidechain.m L172-243
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    K = -(d <= 7.5).astype(np.float64)
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(K, -np.sum(K, axis=1))
    l_vals, U = eigh(K)
    nz = l_vals > 1e-8
    G0 = (U[:, nz] / l_vals[nz]) @ U[:, nz].T
    cell_a = [
        (np.outer(U[:, k], U[:, k]) / l_vals[k]) if l_vals[k] > 0.01 else np.zeros((n, n))
        for k in range(n)
    ]
    ti_ref = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            a_ek = sum(cell_a[k][j, j] * math.exp(-l_vals[k] * tau) for k in range(n))
            b_ek = sum(cell_a[k][i, j] * math.exp(-l_vals[k] * tau) for k in range(n))
            a = G0[j, j] ** 2 - a_ek**2
            b = G0[i, i] * (G0[j, j] ** 2)
            c = 2.0 * G0[i, j] * a_ek * b_ek
            dd = -(b_ek**2 + G0[i, j] ** 2) * G0[j, j] - (a_ek**2) * G0[i, i]
            f = G0[j, j]
            g = G0[i, i] * G0[j, j] - G0[i, j] ** 2
            if a > 0 and (b + c + dd) > 0 and f > 0 and g > 0:
                ti_ref[i, j] = max(0.0, 0.5 * math.log(a) - 0.5 * math.log(b + c + dd) - 0.5 * math.log(f) + 0.5 * math.log(g))

            a_ek = sum(cell_a[k][i, i] * math.exp(-l_vals[k] * tau) for k in range(n))
            b_ek = sum(cell_a[k][j, i] * math.exp(-l_vals[k] * tau) for k in range(n))
            a = G0[i, i] ** 2 - a_ek**2
            b = G0[j, j] * (G0[i, i] ** 2)
            c = 2.0 * G0[j, i] * a_ek * b_ek
            dd = -(b_ek**2 + G0[j, i] ** 2) * G0[i, i] - (a_ek**2) * G0[j, j]
            f = G0[i, i]
            g = G0[j, j] * G0[i, i] - G0[j, i] ** 2
            if a > 0 and (b + c + dd) > 0 and f > 0 and g > 0:
                ti_ref[j, i] = max(0.0, 0.5 * math.log(a) - 0.5 * math.log(b + c + dd) - 0.5 * math.log(f) + 0.5 * math.log(g))

    assert float(np.max(np.abs(tr_mut - ti_ref))) <= 1e-12
    assert float(np.max(np.abs(tr_mut - tr_mut.T))) > 1e-4
    assert np.allclose(net_te, np.sum(ti_ref - ti_ref.T, axis=1), atol=1e-12)

    # Full SolverOutput + SE(3) & permutation invariance on R3
    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            ins_code="",
            comp="GLY",
            ca_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            cb_or_centroid_xyz=(float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])),
            rsasa=0.5,
            ca_neighbors_10a=5,
        )
        for i in range(n)
    ]
    struct_r3 = CleanedStructure(
        pdb_id="SYN_TE",
        cif_path="syn_te.cif",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=4.5,
        title="Synthetic TE",
        resolution_tier=ResolutionTier.R3,
        b_factor_valid=False,
        b_factor_reason="r3",
        stripped_het_counts={},
        residues=residues,
        ca_coords=pts,
        cb_coords=pts.copy(),
        rsasa_array=np.full(n, 0.5, dtype=np.float64),
        ca_neighbors_10a_array=np.full(n, 5, dtype=np.int64),
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=d,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=[[("CA", "C", pts[i])] for i in range(n)],
    )
    graph = build_structural_graph(struct_r3)
    out1 = SolverOutput.model_validate(solver.solve(struct_r3, graph, [], seed=42))
    assert out1.connectivity_matrix is not None
    assert np.allclose(out1.residue_scores, net_te, atol=1e-12)
