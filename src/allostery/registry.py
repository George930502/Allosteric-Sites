"""Canonical single-source 5-Paradigm solver registry for all active allosteric baselines.

Serves as the sole registration source of truth across all 5 MECE paradigms
(``classical``, ``traditional_ml``, ``deep_learning``, ``hybrid``, ``quantum``) plus
``sanity_control`` and quarantined PAVA distance-detrending ablation companions
(``ablation_registry``, opt-in via ``include_ablations=True``) under Protocol v3.5 /
``evalpipe 0.6.0``.

Also exposes public read-only provenance accessors backed by the packaged
``allostery/data/solver_provenance_catalog.json`` catalog so external callers and
scripts never import private ``allostery._*`` modules.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from allostery._ml_runtime import (
    get_tier1_leakage_clean_targets,
    get_tier1_strict_l0_clean_targets,
    get_verified_checkpoint_sha256,
)
from allostery.interface import AllostericSolver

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
    "quantum": "quantum",
    "quantum_propagator": "quantum",
}

CANONICAL_TAXONOMY_GROUPS: tuple[str, ...] = (
    "classical",
    "sanity_control",
    "traditional_ml",
    "deep_learning",
    "hybrid",
    "quantum",
)

ABLATION_COMPANION_PAIRS: tuple[tuple[str, str], ...] = (
    ("stt_kirchhoff", "stt_kirchhoff_detrended"),
    ("gnm_markov", "gnm_markov_detrended"),
    ("bond_to_bond_track_a", "bond_to_bond_track_a_detrended"),
    ("enm_prs_track_a", "enm_prs_track_a_detrended"),
    ("enm_prs_anm", "enm_prs_anm_detrended"),
    ("ohm", "ohm_detrended"),
)


@dataclass(frozen=True)
class SolverSpec:
    """Lazy registration entry for an active or quarantined ablation ``AllostericSolver``."""

    name: str
    module_path: str
    class_name: str
    taxonomy_group: str
    track: str
    hybrid_subtype: str | None = None
    is_ablation: bool = False
    solver_cls: type[AllostericSolver] | None = None

    def load(self) -> type[AllostericSolver]:
        if self.solver_cls is not None:
            return self.solver_cls
        mod = importlib.import_module(self.module_path)
        cls = getattr(mod, self.class_name)
        return cls


_BUILTIN_SPECS: tuple[SolverSpec, ...] = (
    # Classical Physics — Track A
    SolverSpec("stt_kirchhoff", "allostery.classical.graph_diffusion", "STTKirchhoffSolver", "classical", "A"),
    SolverSpec("gnm_markov", "allostery.classical.graph_diffusion", "GNMMarkovSolver", "classical", "A"),
    SolverSpec(
        "bond_to_bond_track_a",
        "allostery.classical.graph_diffusion",
        "BondToBondTrackASolver",
        "classical",
        "A",
    ),
    SolverSpec("enm_prs_track_a", "allostery.classical.elastic_networks", "ENMPRSTrackASolver", "classical", "A"),
    SolverSpec("essa_track_a", "allostery.classical.elastic_networks", "ESSATrackASolver", "classical", "A"),
    SolverSpec("rin_betweenness", "allostery.classical.graph_diffusion", "RINBetweennessSolver", "classical", "A"),
    SolverSpec("qdgp_saarinen", "allostery.classical.graph_diffusion", "QDGPSaarinenSolver", "classical", "A"),
    # Classical Physics — Track B
    SolverSpec(
        "bond_to_bond_bagpype",
        "allostery.classical.graph_diffusion",
        "BondToBondBagPypeSolver",
        "classical",
        "B",
    ),
    SolverSpec("enm_prs_anm", "allostery.classical.elastic_networks", "ENMPRSANMSolver", "classical", "B"),
    SolverSpec("essa_prody", "allostery.classical.elastic_networks", "ESSAProDySolver", "classical", "B"),
    SolverSpec("sbsmma", "allostery.classical.elastic_networks", "SBSMMASolver", "classical", "B"),
    SolverSpec("ohm", "allostery.classical.percolation_rigidity", "OhmSolver", "classical", "B"),
    SolverSpec(
        "frustratometer_awsem",
        "allostery.classical.percolation_rigidity",
        "FrustratometerSolver",
        "classical",
        "B",
    ),
    SolverSpec("fpocket_volume", "allostery.classical.cavity_geometry", "FPocketVolumeSolver", "classical", "B"),
    SolverSpec("ghecom", "allostery.classical.cavity_geometry", "GHECOMSolver", "classical", "B"),
    SolverSpec("pykvfinder", "allostery.classical.cavity_geometry", "PyKVFinderSolver", "classical", "B"),
    SolverSpec("autosite", "allostery.classical.cavity_geometry", "AutoSiteSolver", "classical", "B"),
    SolverSpec(
        "gnm_transfer_entropy",
        "allostery.classical.elastic_networks",
        "GNMTransferEntropySolver",
        "classical",
        "B",
    ),
    # Sanity Controls — Track A
    SolverSpec("random_noise", "evalpipe.sanity_solvers", "RandomNoiseSolver", "sanity_control", "A"),
    SolverSpec("naive_proximity", "evalpipe.sanity_solvers", "NaiveProximitySolver", "sanity_control", "A"),
    # Traditional ML — Track B
    SolverSpec("fpocket", "allostery.ml.pocket_descriptors", "FPocketPocketScoreSolver", "traditional_ml", "B"),
    SolverSpec(
        "fpocket_drug_score", "allostery.ml.pocket_descriptors", "FPocketDrugScoreSolver", "traditional_ml", "B"
    ),
    SolverSpec("p2rank", "allostery.ml.pocket_descriptors", "P2RankSolver", "traditional_ml", "B"),
    # Deep Learning — Track B
    SolverSpec("pocketminer", "allostery.dl.geometric_gnn", "PocketMinerSolver", "deep_learning", "B"),
    SolverSpec("pesto", "allostery.dl.geometric_gnn", "PeSToSolver", "deep_learning", "B"),
    SolverSpec("grasp", "allostery.dl.geometric_gnn", "GrASPSolver", "deep_learning", "B"),
    SolverSpec("vn_egnn", "allostery.dl.geometric_gnn", "VNEGNNSolver", "deep_learning", "B"),
    SolverSpec("unisite_3d", "allostery.dl.geometric_gnn", "UniSite3DSolver", "deep_learning", "B"),
    SolverSpec("bindembed21", "allostery.dl.foundation_models", "BindEmbed21Solver", "deep_learning", "B"),
    SolverSpec("cryptobench", "allostery.dl.foundation_models", "CryptoBenchSolver", "deep_learning", "B"),
    SolverSpec("unisite_1d", "allostery.dl.foundation_models", "UniSite1DSolver", "deep_learning", "B"),
    SolverSpec("seq2pocket", "allostery.dl.foundation_models", "Seq2PocketSolver", "deep_learning", "B"),
    SolverSpec("seq2pocket_cbs", "allostery.dl.foundation_models", "Seq2PocketCBSSolver", "deep_learning", "B"),
    SolverSpec("af2bind", "allostery.dl.foundation_models", "AF2BindSolver", "deep_learning", "B"),
    SolverSpec("kalasanty", "allostery.dl.voxel_cnn", "KalasantySolver", "deep_learning", "B"),
    SolverSpec("puresnet_v1", "allostery.dl.voxel_cnn", "PUResNetSolver", "deep_learning", "B"),
    # Formal Hybrid — Track B (H-CC, H-CM, H-CD, H-MD, H-CMD)
    SolverSpec("essa_fpocket", "allostery.hybrid.classical_hybrid", "ESSAFPocketSolver", "hybrid", "B", "H-CC"),
    SolverSpec("apop", "allostery.hybrid.classical_hybrid", "APOPSolver", "hybrid", "B", "H-CC"),
    SolverSpec("allopred", "allostery.hybrid.learned_hybrid", "AlloPredSolver", "hybrid", "B", "H-CM"),
    SolverSpec("deeppocket", "allostery.hybrid.learned_hybrid", "DeepPocketSolver", "hybrid", "B", "H-CD"),
    SolverSpec("mef_allosite", "allostery.hybrid.learned_hybrid", "MEFAlloSiteSolver", "hybrid", "B", "H-CMD"),
    SolverSpec("deepallo", "allostery.hybrid.learned_hybrid", "DeepAlloSolver", "hybrid", "B", "H-CMD"),
    SolverSpec("ifsite", "allostery.hybrid.learned_hybrid", "IFSiteSolver", "hybrid", "B", "H-MD"),
    # Pure Quantum — Track B
    SolverSpec(
        "ctqw_rin_mohtashim",
        "allostery.quantum.quantum_walks",
        "CTQWRINMohtashimSolver",
        "quantum",
        "B",
    ),
)

_BUILTIN_ABLATION_SPECS: tuple[SolverSpec, ...] = (
    # Quarantined PAVA-detrended classical companion solvers
    SolverSpec(
        "stt_kirchhoff_detrended",
        "allostery.classical.graph_diffusion",
        "STTKirchhoffDetrendedSolver",
        "classical",
        "A",
        is_ablation=True,
    ),
    SolverSpec(
        "gnm_markov_detrended",
        "allostery.classical.graph_diffusion",
        "GNMMarkovDetrendedSolver",
        "classical",
        "A",
        is_ablation=True,
    ),
    SolverSpec(
        "bond_to_bond_track_a_detrended",
        "allostery.classical.graph_diffusion",
        "BondToBondTrackADetrendedSolver",
        "classical",
        "A",
        is_ablation=True,
    ),
    SolverSpec(
        "enm_prs_track_a_detrended",
        "allostery.classical.elastic_networks",
        "ENMPRSTrackADetrendedSolver",
        "classical",
        "A",
        is_ablation=True,
    ),
    SolverSpec(
        "enm_prs_anm_detrended",
        "allostery.classical.elastic_networks",
        "ENMPRSANMDetrendedSolver",
        "classical",
        "B",
        is_ablation=True,
    ),
    SolverSpec(
        "ohm_detrended",
        "allostery.classical.percolation_rigidity",
        "OhmDetrendedSolver",
        "classical",
        "B",
        is_ablation=True,
    ),
)

_REGISTRY: dict[str, SolverSpec] = {spec.name: spec for spec in _BUILTIN_SPECS}
ablation_registry: dict[str, SolverSpec] = {spec.name: spec for spec in _BUILTIN_ABLATION_SPECS}
_CLASS_NAME_TO_SLUG: dict[str, str] = {
    spec.class_name: spec.name for spec in (*_BUILTIN_SPECS, *_BUILTIN_ABLATION_SPECS)
}


def _normalize_paradigm(paradigm: str | None) -> str | None:
    if paradigm is None:
        return None
    key = paradigm.strip().lower()
    if key not in PARADIGM_ALIASES:
        valid = ", ".join(sorted(set(PARADIGM_ALIASES.values())))
        raise ValueError(f"Unknown paradigm/taxonomy_group {paradigm!r}; expected one of: {valid}")
    return PARADIGM_ALIASES[key]


def get_solver_registry(include_ablations: bool = False) -> dict[str, SolverSpec]:
    """Return a shallow copy of the solver spec registry (optionally including ablations)."""
    if include_ablations:
        return {**_REGISTRY, **ablation_registry}
    return dict(_REGISTRY)


def _iter_specs(
    *,
    paradigm: str | None = None,
    include_sanity: bool = True,
    include_ablations: bool = False,
    hybrid_subtype: str | None = None,
    track: str | None = None,
) -> list[SolverSpec]:
    norm_p = _normalize_paradigm(paradigm)
    pool = get_solver_registry(include_ablations=include_ablations).values()
    out: list[SolverSpec] = []
    for spec in pool:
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


def list_solvers(
    paradigm: str | None = None,
    *,
    include_sanity: bool = True,
    include_ablations: bool = False,
    hybrid_subtype: str | None = None,
    track: str | None = None,
) -> tuple[str, ...]:
    """Return registered solver names matching optional paradigm/subtype/track/ablation filters."""
    return tuple(
        spec.name
        for spec in _iter_specs(
            paradigm=paradigm,
            include_sanity=include_sanity,
            include_ablations=include_ablations,
            hybrid_subtype=hybrid_subtype,
            track=track,
        )
    )


def is_ablation_solver(name: str) -> bool:
    """Return True iff ``name`` is quarantined in ``ablation_registry``."""
    return name in ablation_registry


def get_solver_spec(name: str, *, include_ablations: bool = True) -> SolverSpec:
    """Return the :class:`SolverSpec` for ``name`` from the active (or ablation) registry."""
    spec = _REGISTRY.get(name)
    if spec is None and include_ablations:
        spec = ablation_registry.get(name)
    if spec is None:
        raise KeyError(
            f"Unknown solver {name!r}. Use list_solvers(include_ablations=True) to inspect available solvers."
        )
    return spec


def resolve_solver(name: str, *, include_ablations: bool = True) -> type[AllostericSolver]:
    """Lazily resolve and return the solver class registered under ``name``.

    Quarantined ``ablation_registry`` companions remain callable by name by default
    (``include_ablations=True``), or can be strictly excluded via ``include_ablations=False``.
    """
    return get_solver_spec(name, include_ablations=include_ablations).load()


def get_solver_class_by_classname(class_name: str) -> type[AllostericSolver]:
    """Lazily resolve a registered solver class by Python class name (for package ``__getattr__``)."""
    slug = _CLASS_NAME_TO_SLUG.get(class_name)
    if slug is None:
        raise KeyError(class_name)
    return resolve_solver(slug, include_ablations=True)


def get_solver(name: str, **kwargs: Any) -> AllostericSolver:
    """Instantiate and return the solver registered under ``name``."""
    cls = resolve_solver(name, include_ablations=True)
    return cls(**kwargs)


def get_solvers(
    paradigm: str | None = None,
    *,
    include_sanity: bool = True,
    include_ablations: bool = False,
    hybrid_subtype: str | None = None,
    track: str | None = None,
) -> dict[str, type[AllostericSolver]]:
    """Return a ``{solver_name: solver_cls}`` mapping for all matching registered solvers."""
    return {
        spec.name: spec.load()
        for spec in _iter_specs(
            paradigm=paradigm,
            include_sanity=include_sanity,
            include_ablations=include_ablations,
            hybrid_subtype=hybrid_subtype,
            track=track,
        )
    }


def register_solver(
    name: str,
    solver_cls: type[AllostericSolver],
    *,
    taxonomy_group: str = "quantum",
    track: str = "B",
    hybrid_subtype: str | None = None,
    is_ablation: bool = False,
    overwrite: bool = False,
) -> None:
    """Register an additional solver into the active registry or ``ablation_registry``."""
    norm_group = _normalize_paradigm(taxonomy_group)
    assert norm_group is not None
    target_map = ablation_registry if is_ablation else _REGISTRY
    other_map = _REGISTRY if is_ablation else ablation_registry
    if (name in target_map or name in other_map) and not overwrite:
        raise ValueError(f"Solver {name!r} is already registered; pass overwrite=True to replace it.")
    if overwrite:
        other_map.pop(name, None)
    spec = SolverSpec(
        name=name,
        module_path=solver_cls.__module__,
        class_name=solver_cls.__name__,
        taxonomy_group=norm_group,
        track=track,
        hybrid_subtype=hybrid_subtype,
        is_ablation=is_ablation,
        solver_cls=solver_cls,
    )
    target_map[name] = spec
    _CLASS_NAME_TO_SLUG[solver_cls.__name__] = name


def unregister_solver(name: str) -> None:
    """Remove a dynamically registered solver from active or ablation registries (isolated tests)."""
    spec = _REGISTRY.pop(name, None)
    if spec is None:
        spec = ablation_registry.pop(name, None)
    if spec is not None and _CLASS_NAME_TO_SLUG.get(spec.class_name) == name:
        del _CLASS_NAME_TO_SLUG[spec.class_name]


def total_active_solvers(
    *,
    include_sanity: bool = True,
    include_ablations: bool = False,
) -> int:
    """Return total count of currently registered active solvers (optionally excluding sanity or adding ablations)."""
    return len(list_solvers(include_sanity=include_sanity, include_ablations=include_ablations))


__all__ = [
    "ABLATION_COMPANION_PAIRS",
    "CANONICAL_TAXONOMY_GROUPS",
    "PARADIGM_ALIASES",
    "SolverSpec",
    "ablation_registry",
    "get_solver",
    "get_solver_class_by_classname",
    "get_solver_registry",
    "get_solver_spec",
    "get_solvers",
    "get_tier1_leakage_clean_targets",
    "get_tier1_strict_l0_clean_targets",
    "get_verified_checkpoint_sha256",
    "is_ablation_solver",
    "list_solvers",
    "register_solver",
    "resolve_solver",
    "total_active_solvers",
    "unregister_solver",
]
