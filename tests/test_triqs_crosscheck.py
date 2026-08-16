"""Cross-checks against independent implementations in TRIQS itself.

Everything else in the suite validates qutbzoo against closed forms or
against its own invariants. These compare it to code written by someone
else, which is the only way to catch a convention we have applied
*consistently* but wrongly.

Skipped when TRIQS is not importable -- it is an optional dependency.
"""

import numpy as np
import pytest

triqs = pytest.importorskip("triqs", reason="TRIQS not available")

from triqs.lattice.super_lattice import TBSuperLattice          # noqa: E402
from triqs.lattice.tight_binding import TBLattice               # noqa: E402

from qutbzoo import square                                      # noqa: E402

RNG = np.random.default_rng(7)
KPTS = np.column_stack([RNG.uniform(-0.5, 0.5, size=(12, 2)), np.zeros(12)])


def _triqs_plaquette():
    t = -1.0  # TRIQS takes the matrix element directly; qutbzoo's square(t=1) stores -1
    hop = {(1, 0): [[t]], (-1, 0): [[t]], (0, 1): [[t]], (0, -1): [[t]]}
    L = TBLattice(units=[(1, 0, 0), (0, 1, 0)], hoppings=hop,
                  orbital_names=["a"], orbital_positions=[(0.0, 0.0, 0.0)])
    return TBSuperLattice(tb_lattice=L, super_lattice_units=[(2, 0), (0, 2)])


def test_supercell_matches_triqs_superlattice():
    """qutbzoo's coset expansion against TRIQS's TBSuperLattice."""
    SL = _triqs_plaquette()
    mine = square(t=1.0).supercell(2, 2)
    assert SL.n_orbitals == mine.layout.dim
    assert np.allclose(np.asarray(SL.units), mine.units[:2, :2])

    theirs = SL.fourier(KPTS)
    for i, k in enumerate(KPTS):
        assert np.allclose(np.sort(np.linalg.eigvalsh(theirs[i])),
                           np.sort(np.linalg.eigvalsh(mine.hk(k))), atol=1e-12)


def test_nambu_matches_the_conventional_bdg_construction():
    """Against the standard hand-rolled Nambu block used in plaquette CDMFT
    scripts, ``[[H(k), 0], [0, -H(k)^T]]``.

    That form is only valid for an inversion-symmetric model -- which the
    square lattice is -- so this pins qutbzoo's general ``-H(-k)^*`` against
    the widely used special case where the two must agree. The tests in
    test_pairing.py cover the case where they do *not*.
    """
    SL = _triqs_plaquette()
    nb = square(t=1.0).supercell(2, 2).to_spinful().nambu()
    theirs_all = SL.fourier(KPTS)
    for i, k in enumerate(KPTS):
        Hk = np.asarray(theirs_all[i])
        block = np.zeros((8, 8), dtype=complex)
        block[:4, :4] = Hk
        block[4:, 4:] = -Hk.T
        want = np.sort(np.concatenate([np.linalg.eigvalsh(block)] * 2))  # x2 for spin
        assert np.allclose(want, np.sort(np.linalg.eigvalsh(nb.hk(k))), atol=1e-12)
