"""Classical physics allosteric solvers and canonical registry.

Exports 27 classical baselines (21 standard solvers + 6 distance-detrended companions;
11 Track A fixed-graph solvers + 16 Track B-Physics custom-representation solvers)
organized into 5 semantic physics modules:
- ``graph_diffusion``: Kirchhoff, Markov, Bond-to-Bond, and RIN graph-theoretic solvers.
- ``elastic_networks``: GNM/ANM PRS, ESSA, SBSMMA, EnCoM (NRGTEN), and Bio3D NMA-CNA.
- ``percolation_rigidity``: Ohm percolation, AWSEM Frustratometer, and ProFlex pebble-game rigidity.
- ``cavity_geometry``: FPocket, GHECOM, pyKVFinder, and AutoSite cavity/affinity-grid solvers.
- ``conformational_modes``: All-atom OpenMM Lanczos + ZIG-ZAG + FPocket (COVIB).
"""

from __future__ import annotations

from allostery.classical.cavity_geometry import (
    AutoSiteSolver,
    FPocketSolver,
    GHECOMSolver,
    PyKVFinderSolver,
)
from allostery.classical.conformational_modes import (
    COVIBOpenSolver,
    COVIBPaperFaithfulSolver,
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
    # Track B-Physics (14 standard + 2 detrended)
    "bond_to_bond_bagpype": BondToBondBagPypeSolver,
    "enm_prs_anm": ENMPRSANMSolver,
    "enm_prs_anm_detrended": ENMPRSANMDetrendedSolver,
    "essa_prody": ESSAProDySolver,
    "sbsmma": SBSMMASolver,
    "ohm": OhmSolver,
    "ohm_detrended": OhmDetrendedSolver,
    "covib_allatom_zigzag_fpocket": COVIBPaperFaithfulSolver,
    "frustratometer_awsem": FrustratometerSolver,
    "fpocket": FPocketSolver,
    "ghecom": GHECOMSolver,
    "encom_nrgten": EnCoMSolver,
    "pykvfinder": PyKVFinderSolver,
    "autosite": AutoSiteSolver,
    "proflex_rigidity": ProFlexRigiditySolver,
    "bio3d_nma_cna": Bio3DNMACNASolver,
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
    "covib_allatom_zigzag_fpocket",
    "frustratometer_awsem",
    "fpocket",
    "ghecom",
    "encom_nrgten",
    "pykvfinder",
    "autosite",
    "proflex_rigidity",
    "bio3d_nma_cna",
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
    # Track B-Physics standard (14)
    "bond_to_bond_bagpype",
    "enm_prs_anm",
    "essa_prody",
    "sbsmma",
    "ohm",
    "covib_allatom_zigzag_fpocket",
    "frustratometer_awsem",
    "fpocket",
    "ghecom",
    "encom_nrgten",
    "pykvfinder",
    "autosite",
    "proflex_rigidity",
    "bio3d_nma_cna",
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
    "Bio3DNMACNASolver",
    "BondToBondBagPypeSolver",
    "BondToBondTrackADetrendedSolver",
    "BondToBondTrackASolver",
    "COVIBOpenSolver",
    "COVIBPaperFaithfulSolver",
    "ENMPRSANMDetrendedSolver",
    "ENMPRSANMSolver",
    "ENMPRSTrackADetrendedSolver",
    "ENMPRSTrackASolver",
    "ESSAProDySolver",
    "ESSATrackASolver",
    "EnCoMSolver",
    "FPocketSolver",
    "FrustratometerSolver",
    "GHECOMSolver",
    "GNMMarkovDetrendedSolver",
    "GNMMarkovSolver",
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
