"""Canonical single-source solver registry for all active allosteric baselines.

Exposes all 50 active v1.2 baselines with lazy module loading and a clean
extensibility slot for Stage-2 paradigms (e.g., ``quantum_propagator``):
- ``classical`` (25: 11 Track A + 14 Track B)
- ``sanity_control`` (2: ``random_noise``, ``naive_proximity``)
- ``traditional_ml`` (3)
- ``deep_learning`` (13)
- ``hybrid`` (7: ``H-CC``, ``H-CM``, ``H-CD``, ``H-MD``)
- ``quantum_propagator`` (0 active in Stage 1; extensible via :func:`register_solver`)
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from allostery.interface import AllostericSolver

EXPECTED_ACTIVE_COUNT: int = 50

PARADIGM_ALIASES: dict[str, str] = {
    "classical": "classical",
    "classical_physics": "classical",
    "traditional_ml": "traditional_ml",
    "ml": "traditional_ml",
    "deep_learning": "deep_learning",
    "dl": "deep_learning",
    "hybrid": "hybrid",
    "hybrid_prior": "hybrid",
    "sanity": "sanity_control",
    "sanity_control": "sanity_control",
    "quantum": "quantum_propagator",
    "quantum_propagator": "quantum_propagator",
}

CANONICAL_TAXONOMY_GROUPS: tuple[str, ...] = (
    "classical",
    "sanity_control",
    "traditional_ml",
    "deep_learning",
    "hybrid",
    "quantum_propagator",
)


@dataclass(frozen=True)
class SolverSpec:
    """Lazy registration entry for an active ``AllostericSolver``."""

    name: str
    module_path: str
    class_name: str
    taxonomy_group: str
    track: str
    hybrid_subtype: str | None = None
    solver_cls: type[AllostericSolver] | None = None

    def load(self) -> type[AllostericSolver]:
        if self.solver_cls is not None:
            return self.solver_cls
        mod = importlib.import_module(self.module_path)
        cls = getattr(mod, self.class_name)
        return cls


_BUILTIN_SPECS: tuple[SolverSpec, ...] = (
    # Classical Physics — Track A (11)
    SolverSpec("stt_kirchhoff", "allostery.classical.graph_diffusion", "STTKirchhoffSolver", "classical", "A"),
    SolverSpec("stt_kirchhoff_detrended", "allostery.classical.graph_diffusion", "STTKirchhoffDetrendedSolver", "classical", "A"),
    SolverSpec("stt_kirchhoff_compliance", "allostery.classical.graph_diffusion", "STTKirchhoffComplianceSolver", "classical", "A"),
    SolverSpec("gnm_markov", "allostery.classical.graph_diffusion", "GNMMarkovSolver", "classical", "A"),
    SolverSpec("gnm_markov_detrended", "allostery.classical.graph_diffusion", "GNMMarkovDetrendedSolver", "classical", "A"),
    SolverSpec("bond_to_bond_track_a", "allostery.classical.graph_diffusion", "BondToBondTrackASolver", "classical", "A"),
    SolverSpec("bond_to_bond_track_a_detrended", "allostery.classical.graph_diffusion", "BondToBondTrackADetrendedSolver", "classical", "A"),
    SolverSpec("enm_prs_track_a", "allostery.classical.elastic_networks", "ENMPRSTrackASolver", "classical", "A"),
    SolverSpec("enm_prs_track_a_detrended", "allostery.classical.elastic_networks", "ENMPRSTrackADetrendedSolver", "classical", "A"),
    SolverSpec("essa_track_a", "allostery.classical.elastic_networks", "ESSATrackASolver", "classical", "A"),
    SolverSpec("rin_betweenness", "allostery.classical.graph_diffusion", "RINBetweennessSolver", "classical", "A"),
    # Classical Physics — Track B (14)
    SolverSpec("bond_to_bond_bagpype", "allostery.classical.graph_diffusion", "BondToBondBagPypeSolver", "classical", "B"),
    SolverSpec("enm_prs_anm", "allostery.classical.elastic_networks", "ENMPRSANMSolver", "classical", "B"),
    SolverSpec("enm_prs_anm_detrended", "allostery.classical.elastic_networks", "ENMPRSANMDetrendedSolver", "classical", "B"),
    SolverSpec("essa_prody", "allostery.classical.elastic_networks", "ESSAProDySolver", "classical", "B"),
    SolverSpec("sbsmma", "allostery.classical.elastic_networks", "SBSMMASolver", "classical", "B"),
    SolverSpec("ohm", "allostery.classical.percolation_rigidity", "OhmSolver", "classical", "B"),
    SolverSpec("ohm_detrended", "allostery.classical.percolation_rigidity", "OhmDetrendedSolver", "classical", "B"),
    SolverSpec("frustratometer_awsem", "allostery.classical.percolation_rigidity", "FrustratometerSolver", "classical", "B"),
    SolverSpec("fpocket_volume", "allostery.classical.cavity_geometry", "FPocketVolumeSolver", "classical", "B"),
    SolverSpec("ghecom", "allostery.classical.cavity_geometry", "GHECOMSolver", "classical", "B"),
    SolverSpec("pykvfinder", "allostery.classical.cavity_geometry", "PyKVFinderSolver", "classical", "B"),
    SolverSpec("autosite", "allostery.classical.cavity_geometry", "AutoSiteSolver", "classical", "B"),
    SolverSpec("proflex_rigidity", "allostery.classical.percolation_rigidity", "ProFlexRigiditySolver", "classical", "B"),
    SolverSpec("gnm_transfer_entropy", "allostery.classical.elastic_networks", "GNMTransferEntropySolver", "classical", "B"),
    # Sanity Controls — Track A (2)
    SolverSpec("random_noise", "evalpipe.sanity_solvers", "RandomNoiseSolver", "sanity_control", "A"),
    SolverSpec("naive_proximity", "evalpipe.sanity_solvers", "NaiveProximitySolver", "sanity_control", "A"),
    # Traditional ML — Track B (3)
    SolverSpec("fpocket", "allostery.ml.pocket_descriptors", "FPocketPocketScoreSolver", "traditional_ml", "B"),
    SolverSpec("fpocket_drug_score", "allostery.ml.pocket_descriptors", "FPocketDrugScoreSolver", "traditional_ml", "B"),
    SolverSpec("p2rank", "allostery.ml.pocket_descriptors", "P2RankSolver", "traditional_ml", "B"),
    # Deep Learning — Track B (13)
    SolverSpec("pocketminer", "allostery.dl.geometric_gnn", "PocketMinerSolver", "deep_learning", "B"),
    SolverSpec("pesto", "allostery.dl.geometric_gnn", "PeSToSolver", "deep_learning", "B"),
    SolverSpec("grasp", "allostery.dl.geometric_gnn", "GrASPSolver", "deep_learning", "B"),
    SolverSpec("vn_egnn", "allostery.dl.geometric_gnn", "VNEGNNSolver", "deep_learning", "B"),
    SolverSpec("unisite_3d", "allostery.dl.geometric_gnn", "UniSite3DSolver", "deep_learning", "B"),
    SolverSpec("bindembed21", "allostery.dl.plm_foundation", "BindEmbed21Solver", "deep_learning", "B"),
    SolverSpec("cryptobench", "allostery.dl.plm_foundation", "CryptoBenchSolver", "deep_learning", "B"),
    SolverSpec("unisite_1d", "allostery.dl.plm_foundation", "UniSite1DSolver", "deep_learning", "B"),
    SolverSpec("seq2pocket", "allostery.dl.plm_foundation", "Seq2PocketSolver", "deep_learning", "B"),
    SolverSpec("seq2pocket_cbs", "allostery.dl.plm_foundation", "Seq2PocketCBSSolver", "deep_learning", "B"),
    SolverSpec("af2bind", "allostery.dl.plm_foundation", "AF2BindSolver", "deep_learning", "B"),
    SolverSpec("kalasanty", "allostery.dl.voxel_cnn", "KalasantySolver", "deep_learning", "B"),
    SolverSpec("puresnet_v1", "allostery.dl.voxel_cnn", "PUResNetSolver", "deep_learning", "B"),
    # Formal Hybrid — Track B (7: H-CC, H-CM, H-CD, H-MD)
    SolverSpec("essa_fpocket", "allostery.hybrid.classical_hybrid", "ESSAFPocketSolver", "hybrid", "B", "H-CC"),
    SolverSpec("apop", "allostery.hybrid.classical_hybrid", "APOPSolver", "hybrid", "B", "H-CC"),
    SolverSpec("allopred", "allostery.hybrid.learned_hybrid", "AlloPredSolver", "hybrid", "B", "H-CM"),
    SolverSpec("deeppocket", "allostery.hybrid.learned_hybrid", "DeepPocketSolver", "hybrid", "B", "H-CD"),
    SolverSpec("mef_allosite", "allostery.hybrid.learned_hybrid", "MEFAlloSiteSolver", "hybrid", "B", "H-MD"),
    SolverSpec("deepallo", "allostery.hybrid.learned_hybrid", "DeepAlloSolver", "hybrid", "B", "H-MD"),
    SolverSpec("ifsite", "allostery.hybrid.learned_hybrid", "IFSiteSolver", "hybrid", "B", "H-MD"),
)

_REGISTRY: dict[str, SolverSpec] = {spec.name: spec for spec in _BUILTIN_SPECS}
_CLASS_NAME_TO_SLUG: dict[str, str] = {spec.class_name: spec.name for spec in _BUILTIN_SPECS}


def _normalize_paradigm(paradigm: str | None) -> str | None:
    if paradigm is None:
        return None
    key = paradigm.strip().lower()
    if key not in PARADIGM_ALIASES:
        valid = ", ".join(sorted(set(PARADIGM_ALIASES.values())))
        raise ValueError(f"Unknown paradigm/taxonomy_group {paradigm!r}; expected one of: {valid}")
    return PARADIGM_ALIASES[key]


def _iter_specs(
    *,
    paradigm: str | None = None,
    include_sanity: bool = True,
    hybrid_subtype: str | None = None,
    track: str | None = None,
) -> list[SolverSpec]:
    norm_p = _normalize_paradigm(paradigm)
    out: list[SolverSpec] = []
    for spec in _REGISTRY.values():
        if not include_sanity and spec.taxonomy_group == "sanity_control" and norm_p != "sanity_control":
            continue
        if norm_p is not None and spec.taxonomy_group != norm_p:
            continue
        if hybrid_subtype is not None and spec.hybrid_subtype != hybrid_subtype:
            continue
        if track is not None and spec.track != track:
            continue
        out.append(spec)
    return out


def list_solver_names(
    paradigm: str | None = None,
    *,
    include_sanity: bool = True,
    hybrid_subtype: str | None = None,
    track: str | None = None,
) -> tuple[str, ...]:
    """Return registered solver names matching optional paradigm/subtype/track filters."""
    return tuple(
        spec.name
        for spec in _iter_specs(
            paradigm=paradigm,
            include_sanity=include_sanity,
            hybrid_subtype=hybrid_subtype,
            track=track,
        )
    )


def get_solver_class(name: str) -> type[AllostericSolver]:
    """Lazily resolve and return the solver class registered under ``name``."""
    spec = _REGISTRY.get(name)
    if spec is None:
        raise KeyError(f"Unknown solver {name!r}. Use list_solver_names() to inspect available solvers.")
    return spec.load()


def get_solver_class_by_classname(class_name: str) -> type[AllostericSolver]:
    """Lazily resolve a registered solver class by Python class name (for ``allostery.__getattr__``)."""
    slug = _CLASS_NAME_TO_SLUG.get(class_name)
    if slug is None:
        raise KeyError(class_name)
    return _REGISTRY[slug].load()


def get_solver(name: str, **kwargs: Any) -> AllostericSolver:
    """Instantiate and return the solver registered under ``name``."""
    cls = get_solver_class(name)
    return cls(**kwargs)


def get_solvers(
    paradigm: str | None = None,
    *,
    include_sanity: bool = True,
    hybrid_subtype: str | None = None,
    track: str | None = None,
) -> dict[str, type[AllostericSolver]]:
    """Return a ``{solver_name: solver_cls}`` mapping for all matching registered solvers."""
    return {
        spec.name: spec.load()
        for spec in _iter_specs(
            paradigm=paradigm,
            include_sanity=include_sanity,
            hybrid_subtype=hybrid_subtype,
            track=track,
        )
    }


def register_solver(
    name: str,
    solver_cls: type[AllostericSolver],
    *,
    taxonomy_group: str = "quantum_propagator",
    track: str = "B",
    hybrid_subtype: str | None = None,
    overwrite: bool = False,
) -> None:
    """Register an additional solver (e.g., Stage-2 ``quantum_propagator``) into the registry."""
    norm_group = _normalize_paradigm(taxonomy_group)
    assert norm_group is not None
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"Solver {name!r} is already registered; pass overwrite=True to replace it.")
    spec = SolverSpec(
        name=name,
        module_path=solver_cls.__module__,
        class_name=solver_cls.__name__,
        taxonomy_group=norm_group,
        track=track,
        hybrid_subtype=hybrid_subtype,
        solver_cls=solver_cls,
    )
    _REGISTRY[name] = spec
    _CLASS_NAME_TO_SLUG[solver_cls.__name__] = name


def unregister_solver(name: str) -> None:
    """Remove a dynamically registered solver (useful for isolated tests)."""
    spec = _REGISTRY.pop(name, None)
    if spec is not None and _CLASS_NAME_TO_SLUG.get(spec.class_name) == name:
        del _CLASS_NAME_TO_SLUG[spec.class_name]


def total_active_solvers(*, include_sanity: bool = True) -> int:
    """Return total count of currently registered solvers."""
    return len(list_solver_names(include_sanity=include_sanity))


__all__ = [
    "CANONICAL_TAXONOMY_GROUPS",
    "EXPECTED_ACTIVE_COUNT",
    "PARADIGM_ALIASES",
    "SolverSpec",
    "get_solver",
    "get_solver_class",
    "get_solver_class_by_classname",
    "get_solvers",
    "list_solver_names",
    "register_solver",
    "total_active_solvers",
    "unregister_solver",
]
