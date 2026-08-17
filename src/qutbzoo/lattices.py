"""The lattice zoo.

Every builder returns a spinless, one-orbital-per-site
:class:`~qutbzoo.model.LatticeModel`. Spin, Nambu, spirals and supercells
are transforms applied on top, so a lattice is defined once and reused.

Sign convention: ``t`` is the hopping *amplitude* in ``H = -t sum c^dag c``,
so the stored matrix element is ``-t``. With ``t > 0`` a chain therefore has
``eps(k) = -2t cos(2 pi k)``, its band minimum at the zone centre.
"""

from __future__ import annotations

import numpy as np

from .layout import BasisLayout
from .model import LatticeModel

SQRT3 = np.sqrt(3.0)


def _spinless(n_sites: int) -> BasisLayout:
    return BasisLayout(orbitals_per_site=(1,) * n_sites)


def _pairs(displacements, value):
    """One-orbital hopping dict with ``value`` on every listed displacement.

    Each displacement is stored together with its negative so the result is
    Hermitian by construction.
    """
    out = {}
    m = np.array([[value]], dtype=complex)
    for R in displacements:
        R = tuple(int(n) for n in R)
        minus = tuple(-n for n in R)
        out[R] = out.get(R, np.zeros_like(m)) + m
        out[minus] = out.get(minus, np.zeros_like(m)) + m.conj().T
    return out


def chain(t: float = 1.0) -> LatticeModel:
    """One-dimensional chain. ``eps(k) = -2t cos(2 pi k)``."""
    return LatticeModel(
        units=np.eye(3),
        site_positions=[[0.0, 0.0, 0.0]],
        hoppings=_pairs([(1, 0, 0)], -t),
        layout=_spinless(1),
        dimension=1,
        name="chain",
        high_symmetry={"G": (0.0, 0.0, 0.0), "X": (0.5, 0.0, 0.0)},
    )


def square(t: float = 1.0, tp: float = 0.0) -> LatticeModel:
    """Square lattice with nearest (``t``) and next-nearest (``tp``) hopping.

    ``eps(k) = -2t(cos kx + cos ky) - 4 tp cos kx cos ky``, with
    ``kx = 2 pi k1``, ``ky = 2 pi k2``.
    """
    hop = _pairs([(1, 0, 0), (0, 1, 0)], -t)
    if tp != 0.0:
        for R, m in _pairs([(1, 1, 0), (1, -1, 0)], -tp).items():
            hop[R] = hop.get(R, np.zeros((1, 1), dtype=complex)) + m
    return LatticeModel(
        units=np.eye(3),
        site_positions=[[0.0, 0.0, 0.0]],
        hoppings=hop,
        layout=_spinless(1),
        dimension=2,
        name="square",
        high_symmetry={"G": (0.0, 0.0, 0.0), "X": (0.5, 0.0, 0.0),
                       "M": (0.5, 0.5, 0.0)},
    )


def triangular(t: float = 1.0, tp: float | None = None) -> LatticeModel:
    """Triangular lattice, six nearest neighbours, optionally anisotropic.

    ``tp`` is the hopping along the third bond direction ``a1 - a2``; it
    defaults to ``t``, the isotropic case. The ratio ``tp / t`` interpolates
    between the square lattice (``tp = 0``, the two remaining bond directions
    forming a square net) and the isotropic triangular lattice
    (``tp = t``) -- the axis along which frustration is usually tuned.

    ``eps(k) = -2t[cos(2 pi k1) + cos(2 pi k2)] - 2 tp cos(2 pi (k1 - k2))``.
    """
    if tp is None:
        tp = t
    units = np.array([[1.0, 0.0, 0.0], [0.5, SQRT3 / 2, 0.0], [0.0, 0.0, 1.0]])
    hop = _pairs([(1, 0, 0), (0, 1, 0)], -t)
    for R, m in _pairs([(1, -1, 0)], -tp).items():
        hop[R] = hop.get(R, np.zeros((1, 1), dtype=complex)) + m
    return LatticeModel(
        units=units,
        site_positions=[[0.0, 0.0, 0.0]],
        hoppings=hop,
        layout=_spinless(1),
        dimension=2,
        name="triangular",
        # K is at (1/3, -1/3) for *these* lattice vectors: that is where the
        # band reaches its +3t maximum with zero gradient. (1/3, 1/3) is a
        # generic point (eps = 0, |grad| = 15.4) and putting K there shows up
        # as a spurious kink in any band path through it.
        high_symmetry={"G": (0.0, 0.0, 0.0), "M": (0.5, 0.0, 0.0),
                       "K": (1 / 3, -1 / 3, 0.0)},
    )


def honeycomb(t: float = 1.0) -> LatticeModel:
    """Honeycomb lattice, two sites (A, B) per cell, bond length 1.

    The A->B bonds sit at ``R = (0,0)``, ``(0,-1)`` and ``(-1,0)``, giving
    ``f(k) = -t (1 + e^{-2 pi i k2} + e^{-2 pi i k1})`` with bands
    ``+/-|f(k)|``: a gap of ``6t`` at the zone centre and Dirac points at
    ``k = +/-(1/3, -1/3)``.
    """
    units = np.array(
        [[1.5, SQRT3 / 2, 0.0], [1.5, -SQRT3 / 2, 0.0], [0.0, 0.0, 1.0]]
    )
    ab = np.array([[0.0, -t], [0.0, 0.0]], dtype=complex)  # A -> B
    hop = {}
    for R in [(0, 0, 0), (0, -1, 0), (-1, 0, 0)]:
        minus = tuple(-n for n in R)
        hop[R] = hop.get(R, np.zeros((2, 2), dtype=complex)) + ab
        hop[minus] = hop.get(minus, np.zeros((2, 2), dtype=complex)) + ab.conj().T
    return LatticeModel(
        units=units,
        site_positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        hoppings=hop,
        layout=BasisLayout(
            (1, 1),
            orbital_labels=[{"sublattice": "A"}, {"sublattice": "B"}],
        ),
        dimension=2,
        name="honeycomb",
        # K sits at (1/3, -1/3) for *these* lattice vectors, not the textbook
        # (1/3, 1/3) -- see the Dirac-point test in tests/test_lattices.py
        high_symmetry={"G": (0.0, 0.0, 0.0), "M": (0.5, 0.0, 0.0),
                       "K": (1 / 3, -1 / 3, 0.0)},
    )
