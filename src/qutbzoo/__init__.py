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
from .tmd_continuum import TMDContinuumModel, TMDContinuumParameters
from .tmd_wannier import (
    WSE2_KAPPA_MINUS,
    WSE2_KAPPA_PLUS,
    WSE2_PARAMETERS,
    WSe2ModelBundle,
    generate_wse2_model,
    ivc_momentum_shift,
    kappa_for_ez,
    wse2_continuum,
)

__all__ = [
    "BasisLayout",
    "LatticeModel",
    "chain",
    "honeycomb",
    "square",
    "triangular",
    "TMDContinuumModel",
    "TMDContinuumParameters",
    "WSE2_PARAMETERS",
    "WSE2_KAPPA_PLUS",
    "WSE2_KAPPA_MINUS",
    "WSe2ModelBundle",
    "wse2_continuum",
    "generate_wse2_model",
    "ivc_momentum_shift",
    "kappa_for_ez",
]
