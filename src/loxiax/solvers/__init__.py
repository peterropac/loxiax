"""Solvers: how a structure is evaluated at one wavelength (see :mod:`.base`)."""

from .base import Solver, SolverOutput, jones_product, split_dielectric
from .berreman import Berreman
from .bpm import BPM
from .dtmm import DTMM
from .jones import JonesAssociative, JonesScan, JonesTree
from .raytrace import RayTracer

#: named solvers accepted by ``Propagator(solver=...)``
SOLVERS = {
    "scan": JonesScan(),
    "scan_vector": JonesScan(mode="field"),
    "tree": JonesTree(),
    "associative": JonesAssociative(),
    "berreman": Berreman(),
}

__all__ = ["Solver", "SolverOutput", "JonesScan", "JonesTree", "JonesAssociative", "Berreman",
           "BPM", "DTMM", "RayTracer", "SOLVERS", "split_dielectric", "jones_product"]
