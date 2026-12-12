"""Pure Classical Physics allosteric solvers and canonical registry.

Exports 28 pure-classical baselines (22 standard solvers + 6 distance-detrended companions;
11 Track A fixed-graph solvers + 17 Track B-Physics custom-representation solvers)
organized into 5 semantic physics modules:
- ``graph_diffusion``: Kirchhoff, Markov, Bond-to-Bond, and RIN graph-theoretic solvers.
- ``elastic_networks``: GNM/ANM PRS, ESSA, SBSMMA, EnCoM (NRGTEN), Bio3D NMA-CNA,
  and Analytical GNM Transfer Entropy (Info-GNM-RST).
- ``percolation_rigidity``: Ohm percolation, AWSEM Frustratometer, and ProFlex pebble-game rigidity.
- ``cavity_geometry``: FPocket Volume (pure zero-ML Voronoi convex hull), GHECOM, pyKVFinder,
  and AutoSite cavity/affinity-grid solvers.
- ``conformational_modes``: Binding Leverage (Mitternacht 2011 / STRESS) Cα normal-mode
  surface-probe leverage solver.
"""

from __future__ import annotations

from allostery.classical.cavity_geometry import (
    AutoSiteSolver,
    FPocketVolumeSolver,
    GHECOMSolver,
    PyKVFinderSolver,
)
from allostery.classical.conformational_modes import (
    BindingLeverageSolver,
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
    GNMTransferEntropySolver,
    SBSMMASolver,
)
from allostery.classical.graph_diffusion import (
    BondToBondBagPypeSolver,
    BondToBondTrackADetrendedSolver,
    BondToBondTrackASolver,
    GNMMarkovDetrendedSolver,
    GNMMarkovSolver,
    RINBetweennessSolver,
    STTKirchhoffComplianceSolver,
    STTKirchhoffDetrendedSolver,
    STTKirchhoffSolver,
)
from allostery.classical.percolation_rigidity import (
    FrustratometerSolver,
    OhmDetrendedSolver,
    OhmSolver,
    ProFlexRigiditySolver,
)
from evalpipe.contract import AllostericSolver

CLASSICAL_SOLVER_REGISTRY: dict[str, type[AllostericSolver]] = {
    # Track A (7 standard + 4 detrended)
    "stt_kirchhoff": STTKirchhoffSolver,
    "stt_kirchhoff_detrended": STTKirchhoffDetrendedSolver,
    "stt_kirchhoff_compliance": STTKirchhoffComplianceSolver,
    "gnm_markov": GNMMarkovSolver,
    "gnm_markov_detrended": GNMMarkovDetrendedSolver,
    "bond_to_bond_track_a": BondToBondTrackASolver,
    "bond_to_bond_track_a_detrended": BondToBondTrackADetrendedSolver,
    "enm_prs_track_a": ENMPRSTrackASolver,
    "enm_prs_track_a_detrended": ENMPRSTrackADetrendedSolver,
    "essa_track_a": ESSATrackASolver,
    "rin_betweenness": RINBetweennessSolver,
    # Track B-Physics (15 standard + 2 detrended; pure zero-ML classical only)
    "bond_to_bond_bagpype": BondToBondBagPypeSolver,
    "enm_prs_anm": ENMPRSANMSolver,
    "enm_prs_anm_detrended": ENMPRSANMDetrendedSolver,
    "essa_prody": ESSAProDySolver,
    "sbsmma": SBSMMASolver,
    "ohm": OhmSolver,
    "ohm_detrended": OhmDetrendedSolver,
    "frustratometer_awsem": FrustratometerSolver,
    "fpocket_volume": FPocketVolumeSolver,
    "ghecom": GHECOMSolver,
    "encom_nrgten": EnCoMSolver,
    "pykvfinder": PyKVFinderSolver,
    "autosite": AutoSiteSolver,
    "proflex_rigidity": ProFlexRigiditySolver,
    "bio3d_nma_cna": Bio3DNMACNASolver,
    "binding_leverage_stress": BindingLeverageSolver,
    "gnm_transfer_entropy": GNMTransferEntropySolver,
}

CLASSICAL_TRACK_A_SOLVERS: tuple[str, ...] = (
    "stt_kirchhoff",
    "stt_kirchhoff_detrended",
    "stt_kirchhoff_compliance",
    "gnm_markov",
    "gnm_markov_detrended",
    "bond_to_bond_track_a",
    "bond_to_bond_track_a_detrended",
    "enm_prs_track_a",
    "enm_prs_track_a_detrended",
    "essa_track_a",
    "rin_betweenness",
)

CLASSICAL_TRACK_B_SOLVERS: tuple[str, ...] = (
    "bond_to_bond_bagpype",
    "enm_prs_anm",
    "enm_prs_anm_detrended",
    "essa_prody",
    "sbsmma",
    "ohm",
    "ohm_detrended",
    "frustratometer_awsem",
    "fpocket_volume",
    "ghecom",
    "encom_nrgten",
    "pykvfinder",
    "autosite",
    "proflex_rigidity",
    "bio3d_nma_cna",
    "binding_leverage_stress",
    "gnm_transfer_entropy",
)

CLASSICAL_STANDARD_SOLVERS: tuple[str, ...] = (
    # Track A standard (7)
    "stt_kirchhoff",
    "stt_kirchhoff_compliance",
    "gnm_markov",
    "bond_to_bond_track_a",
    "enm_prs_track_a",
    "essa_track_a",
    "rin_betweenness",
    # Track B-Physics standard (15)
    "bond_to_bond_bagpype",
    "enm_prs_anm",
    "essa_prody",
    "sbsmma",
    "ohm",
    "frustratometer_awsem",
    "fpocket_volume",
    "ghecom",
    "encom_nrgten",
    "pykvfinder",
    "autosite",
    "proflex_rigidity",
    "bio3d_nma_cna",
    "binding_leverage_stress",
    "gnm_transfer_entropy",
)

CLASSICAL_DETRENDED_PAIRS: tuple[tuple[str, str], ...] = (
    ("stt_kirchhoff", "stt_kirchhoff_detrended"),
    ("gnm_markov", "gnm_markov_detrended"),
    ("bond_to_bond_track_a", "bond_to_bond_track_a_detrended"),
    ("enm_prs_track_a", "enm_prs_track_a_detrended"),
    ("enm_prs_anm", "enm_prs_anm_detrended"),
    ("ohm", "ohm_detrended"),
)

__all__ = [
    "CLASSICAL_DETRENDED_PAIRS",
    "CLASSICAL_SOLVER_REGISTRY",
    "CLASSICAL_STANDARD_SOLVERS",
    "CLASSICAL_TRACK_A_SOLVERS",
    "CLASSICAL_TRACK_B_SOLVERS",
    "AutoSiteSolver",
    "BindingLeverageSolver",
    "Bio3DNMACNASolver",
    "BondToBondBagPypeSolver",
    "BondToBondTrackADetrendedSolver",
    "BondToBondTrackASolver",
    "ENMPRSANMDetrendedSolver",
    "ENMPRSANMSolver",
    "ENMPRSTrackADetrendedSolver",
    "ENMPRSTrackASolver",
    "ESSAProDySolver",
    "ESSATrackASolver",
    "EnCoMSolver",
    "FPocketVolumeSolver",
    "FrustratometerSolver",
    "GHECOMSolver",
    "GNMMarkovDetrendedSolver",
    "GNMMarkovSolver",
    "GNMTransferEntropySolver",
    "OhmDetrendedSolver",
    "OhmSolver",
    "ProFlexRigiditySolver",
    "PyKVFinderSolver",
    "RINBetweennessSolver",
    "SBSMMASolver",
    "STTKirchhoffComplianceSolver",
    "STTKirchhoffDetrendedSolver",
    "STTKirchhoffSolver",
]
