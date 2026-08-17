"""Reduced ``(c_up, c_dn^dag)`` Nambu spinor.

Two claims carry the design and are checked directly: the reduced spectrum is
the *undoubled* one (which is what makes it solvable), and its physical
density still matches the plain spinful model despite the particle block
carrying only ``n_up``.
"""

import numpy as np
import pytest

from qutbzoo import chain, honeycomb, square

RNG = np.random.default_rng(555)
KPTS = RNG.uniform(-0.5, 0.5, size=(10, 3))


@pytest.mark.parametrize("model", [chain(t=1.0), square(t=1.0, tp=-0.3), honeycomb(t=1.0)])
def test_reduced_spectrum_is_the_full_one_without_the_doubling(model):
    """The full four-spinor describes two physical states with four
    operators, so every BdG eigenvalue appears twice. The reduced spinor is
    half the size and has each exactly once -- that non-redundancy is the
    whole reason it exists.
    """
    delta = 0.2
    sp = model.to_spinful()
    full = sp.nambu(singlet={(0, 0, 0): delta})
    red = sp.reduced_nambu(singlet={(0, 0, 0): delta})
    assert red.layout.dim == full.layout.dim // 2
    assert red.layout.nambu_is_reduced

    for k in KPTS:
        e_full = np.sort(full.bands([k]).ravel())
        e_red = np.sort(red.bands([k]).ravel())
        assert np.allclose(e_full, np.sort(np.concatenate([e_red] * 2)), atol=1e-12)


def test_reduced_block_structure_is_the_local_particle_hole_pair():
    m = square(t=1.0).to_spinful().reduced_nambu()
    assert m.block_structure().gf_struct == [("block0", 2)]


def test_reduced_hole_block_is_the_conjugate_not_the_transpose():
    """Same distinction as for the full spinor: -t(R)^* and -t(R)^T agree
    only for an inversion-symmetric model."""
    base = chain(t=1.0).add_hopping((2, 0, 0), [[0.3 + 0.4j]]).to_spinful()
    red = base.reduced_nambu()
    n_so = base.layout.n_site_orbitals
    for R, T in base.hoppings.items():
        assert np.allclose(red.hoppings[R][n_so:, n_so:], -T[n_so:, n_so:].conj())


def test_reduced_pairing_lands_in_the_anomalous_quadrant():
    delta = 0.15
    m = square(t=1.0).to_spinful().reduced_nambu(
        singlet={(1, 0, 0): delta, (0, 1, 0): -delta}
    )
    n_so = 1
    assert np.allclose(m.hoppings[(1, 0, 0)][:n_so, n_so:], delta)
    assert np.allclose(m.hoppings[(0, 1, 0)][:n_so, n_so:], -delta)
    # singlet parity: even in R
    assert np.allclose(m.hoppings[(-1, 0, 0)][:n_so, n_so:], delta)


def test_spin_mixing_cannot_enter_the_reduced_basis():
    """Absorbing spin into the Nambu index leaves nowhere for a spin-flip
    term, so it must be refused rather than dropped."""
    mixed = square(t=1.0).to_spinful().add_zeeman([0.3, 0.0, 0.0])
    with pytest.raises(ValueError, match="spin-flipping term"):
        mixed.reduced_nambu()
    # a longitudinal field is fine: it stays spin diagonal
    square(t=1.0).to_spinful().add_zeeman([0.0, 0.0, 0.3]).reduced_nambu()


class TestWithTriqs:
    """Green's-function level checks; skipped without TRIQS."""

    @staticmethod
    def _mesh(beta=12.0, n_iw=1024):
        from triqs.mesh import MeshImFreq

        return MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)

    def test_reduced_density_matches_the_normal_model(self):
        """The reduced particle block holds n_up alone, so the physical
        density needs a factor of two. Without it the filling is halved --
        silently, since the number still looks plausible.
        """
        pytest.importorskip("triqs")
        base = square(t=1.0).to_spinful()
        red = base.reduced_nambu()
        msh = self._mesh()
        for mu in (-0.5, 0.0, 0.6):
            assert abs(red.density(msh, mu=mu, nk=8)
                       - base.density(msh, mu=mu, nk=8)) < 5e-3

    def test_reduced_and_full_nambu_agree_on_density(self):
        pytest.importorskip("triqs")
        delta = 0.15
        sp = square(t=1.0).to_spinful()
        full = sp.nambu(singlet={(0, 0, 0): delta})
        red = sp.reduced_nambu(singlet={(0, 0, 0): delta})
        msh = self._mesh()
        for mu in (-0.4, 0.0, 0.5):
            assert abs(red.density(msh, mu=mu, nk=8)
                       - full.density(msh, mu=mu, nk=8)) < 5e-3

    def test_reduced_hubbard_operator(self):
        """U n_up n_dn = U n_1 - U n_1 n_2 in this basis: a linear term plus
        a quartic one of the opposite sign."""
        pytest.importorskip("triqs")
        from triqs.operators import n

        from qutbzoo.interaction import reduced_nambu_hubbard

        U = 3.0
        m = square(t=1.0).to_spinful().reduced_nambu()
        bs = m.block_structure()
        op = reduced_nambu_hubbard(U, m.layout, bs)
        expected = U * n("block0", 0) - U * n("block0", 0) * n("block0", 1)
        assert op == expected

    def test_reduced_hubbard_rejects_a_normal_basis(self):
        pytest.importorskip("triqs")
        from qutbzoo.interaction import reduced_nambu_hubbard

        m = square(t=1.0).to_spinful()
        with pytest.raises(ValueError, match="specific to the reduced"):
            reduced_nambu_hubbard(2.0, m.layout, m.block_structure())
