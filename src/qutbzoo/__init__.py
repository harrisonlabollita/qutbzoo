"""QuTbZoo -- tight-binding lattice models that emit TRIQS objects.

Build a model, transform it (spin, Nambu, spirals, supercells), then emit
what a solver needs. The basis layout is tracked throughout so that index
conventions are never re-derived by hand.

    >>> from qutbzoo import honeycomb
    >>> m = honeycomb(t=1.0)
    >>> m.bands([[0.0, 0.0, 0.0]]).round(6)
    array([[-3.,  3.]])
"""

from .layout import BasisLayout
from .lattices import chain, honeycomb, square, triangular
from .model import LatticeModel
from .dimer import (
    CorrelatedDimerModel,
    DimerParameters,
    bare_dispersions,
    itinerant_dimer,
)

__all__ = [
    "BasisLayout",
    "LatticeModel",
    "chain",
    "honeycomb",
    "square",
    "triangular",
    "DimerParameters",
    "CorrelatedDimerModel",
    "bare_dispersions",
    "itinerant_dimer",
]
