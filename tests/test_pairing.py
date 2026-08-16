import numpy as np
import pytest

from _models import complex_chain, haldane_like
from qutbzoo import chain, honeycomb, square
from qutbzoo.pairing import I_SIGMA_Y, triplet_spin_matrix

RNG = np.random.default_rng(31415)
KPTS = RNG.uniform(-0.5, 0.5, size=(12, 3))


@pytest.mark.parametrize(
    "model", [chain(), square(tp=-0.3), honeycomb(), complex_chain(), haldane_like()]
)
def test_pairing_free_nambu_is_particle_plus_conjugated_hole(model):
    """The hole block is -H(-k)^*, not -H(k)^T. Those coincide only for an
    inversion-symmetric model, which is why complex_chain and haldane_like
    are in this list -- without them the distinction is untestable.
    """
    m = model.to_spinful().nambu()
    assert m.layout.dim == 4 * model.layout.dim
    for k in KPTS:
        particle = model.bands([k]).ravel()
        hole = -model.bands([-k]).ravel()
        want = np.sort(np.concatenate([particle, particle, hole, hole]))
        assert np.allclose(np.sort(m.bands([k]).ravel()), want, atol=1e-10)


@pytest.mark.parametrize(
    "model", [chain(), square(tp=-0.3), complex_chain(), haldane_like()]
)
def test_bdg_spectrum_has_particle_hole_symmetry(model):
    """E(k) and -E(-k) must be the same multiset -- the defining property of
    a BdG Hamiltonian, and independent of the tests above."""
    m = model.to_spinful().nambu(singlet={(0, 0, 0): 0.15})
    for k in KPTS:
        assert np.allclose(np.sort(m.bands([k]).ravel()),
                           np.sort(-m.bands([-k]).ravel()), atol=1e-10)


@pytest.mark.parametrize("mu", [0.0, 0.6])
def test_onsite_swave_opens_the_textbook_gap(mu):
    """+/- sqrt((eps - mu)^2 + delta^2), doubly degenerate."""
    delta, t = 0.25, 1.0
    base = square(t=t).add_onsite([[-mu]])
    m = base.to_spinful().nambu(singlet={(0, 0, 0): delta})
    for k in KPTS:
        eps = base.bands([k]).ravel()[0]
        e = np.sqrt(eps**2 + delta**2)
        assert np.allclose(np.sort(m.bands([k]).ravel()), [-e, -e, e, e], atol=1e-10)


def test_dwave_bond_pairing_has_nodes_on_the_zone_diagonal():
    """The point of bond pairing: d_{x2-y2} vanishes where cos kx = cos ky.
    At (1/4, 1/4) both the dispersion and the gap function vanish, so all
    four BdG branches touch zero; at (1/2, 0) the dispersion still vanishes
    but the gap is maximal, giving +/- 4*delta.
    """
    delta = 0.1
    m = square(t=1.0).to_spinful().nambu(
        singlet={(1, 0, 0): delta, (0, 1, 0): -delta}
    )
    assert np.allclose(m.bands([[0.25, 0.25, 0.0]]).ravel(), 0.0, atol=1e-12)
    gapped = np.sort(m.bands([[0.5, 0.0, 0.0]]).ravel())
    assert np.allclose(gapped, [-4 * delta, -4 * delta, 4 * delta, 4 * delta], atol=1e-10)


def test_dwave_partner_displacements_are_generated():
    """Callers give (1,0,0) and (0,1,0); the (-1,0,0) and (0,-1,0) partners
    must appear on their own, or the gap function would not be real."""
    delta = 0.1
    m = square(t=1.0).to_spinful().nambu(
        singlet={(1, 0, 0): delta, (0, 1, 0): -delta}
    )
    N = m.layout.dim // 2
    for R, sign in [((-1, 0, 0), +1), ((0, -1, 0), -1)]:
        anomalous = m.hoppings[R][:N, N:]
        assert np.allclose(anomalous, sign * delta * np.kron(I_SIGMA_Y, np.eye(1)))


def test_nambu_block_structure():
    """Spectra cannot see which quadrant a block landed in, so check the
    quadrants directly against their definitions."""
    delta = 0.2
    base = complex_chain().to_spinful()
    m = base.nambu(singlet={(0, 0, 0): delta})
    N = base.layout.dim
    for R, block in m.hoppings.items():
        minus = tuple(-n for n in R)
        t = base.hoppings.get(R, np.zeros((N, N), dtype=complex))
        assert np.allclose(block[:N, :N], t)
        assert np.allclose(block[N:, N:], -t.conj())
        # lower-left at R is the dagger of the upper-right at -R
        assert np.allclose(block[N:, :N], m.hoppings[minus][:N, N:].conj().T)


def test_triplet_d_in_plane_gives_equal_spin_pairing():
    """The reason for the four-component spinor: an in-plane d-vector pairs
    up-up and down-down, which the reduced (c_up, c_dn^dag) basis has no
    slot for. An out-of-plane d gives the Sz=0 triplet instead."""
    equal_spin = triplet_spin_matrix([1.0, 0.0, 0.0])
    assert np.allclose(equal_spin, np.diag([-1.0, 1.0]))    # up-up and dn-dn
    sz_zero = triplet_spin_matrix([0.0, 0.0, 1.0])
    assert np.allclose(np.diag(sz_zero), 0.0)               # only up-dn
    assert np.allclose(sz_zero, sz_zero.T)                  # triplet: symmetric

    m = square(t=1.0).to_spinful().nambu(
        triplet={(1, 0, 0): 0.2}, d_vector=[1.0, 0.0, 0.0]
    )
    N = m.layout.dim // 2
    anomalous = m.hoppings[(1, 0, 0)][:N, N:]
    assert abs(anomalous[0, 0]) > 1e-12                     # up-up pairing present


def test_triplet_is_odd_in_R_and_singlet_is_even():
    """Parity is generated, not assumed: swapping which channel a given
    amplitude goes into must flip the sign of the -R partner."""
    amp = 0.3
    s = square(t=1.0).to_spinful().nambu(singlet={(1, 0, 0): amp})
    p = square(t=1.0).to_spinful().nambu(triplet={(1, 0, 0): amp},
                                         d_vector=[1.0, 0.0, 0.0])
    N = s.layout.dim // 2
    assert np.allclose(s.hoppings[(-1, 0, 0)][:N, N:], s.hoppings[(1, 0, 0)][:N, N:])
    assert np.allclose(p.hoppings[(-1, 0, 0)][:N, N:], -p.hoppings[(1, 0, 0)][:N, N:])


def test_wrong_parity_pairing_is_rejected():
    """A caller who writes singlet pairing odd in R has written something
    that is not a singlet; say so rather than silently symmetrising."""
    base = square(t=1.0).to_spinful()
    with pytest.raises(ValueError, match="inconsistent with singlet parity"):
        base.nambu(singlet={(1, 0, 0): 0.1, (-1, 0, 0): -0.1})
    with pytest.raises(ValueError, match="inconsistent with triplet parity"):
        base.nambu(triplet={(1, 0, 0): 0.1, (-1, 0, 0): 0.1},
                   d_vector=[1.0, 0.0, 0.0])


def test_nambu_error_cases():
    with pytest.raises(ValueError, match="needs a spinful model"):
        chain().nambu()
    with pytest.raises(ValueError, match="already Nambu-doubled"):
        chain().to_spinful().nambu().nambu()
    with pytest.raises(ValueError, match="already carries a spin index"):
        chain().to_spinful().nambu().to_spinful()
    with pytest.raises(NotImplementedError, match="before Nambu doubling"):
        chain().to_spinful().nambu().add_zeeman([0, 0, 0.1])


def test_plaquette_pipeline_composes():
    """The case-1 path end to end: supercell, then spin, then Nambu with
    d-wave bond pairing across the plaquette."""
    delta = 0.1
    m = (square(t=1.0, tp=-0.3)
         .supercell(2, 2)
         .to_spinful()
         .nambu(singlet={(1, 0, 0): delta, (0, 1, 0): -delta}))
    assert m.layout.n_sites == 4
    assert m.layout.dim == 16          # 4 sites x 2 spin x 2 Nambu
    assert m.layout.spin_kind == "NonColinear"
    for k in KPTS:                     # still a valid BdG Hamiltonian
        assert np.allclose(np.sort(m.bands([k]).ravel()),
                           np.sort(-m.bands([-k]).ravel()), atol=1e-10)
