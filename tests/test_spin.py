import numpy as np
import pytest

from _models import haldane_like
from qutbzoo import chain, honeycomb, square
from qutbzoo.spin import spin_matrix

RNG = np.random.default_rng(4242)
KPTS = RNG.uniform(-0.5, 0.5, size=(12, 3))


@pytest.mark.parametrize("model", [chain(), square(tp=-0.3), honeycomb(), haldane_like()])
def test_to_spinful_doubles_every_band(model):
    sp = model.to_spinful()
    assert sp.layout.dim == 2 * model.layout.dim
    assert sp.layout.has_spin
    for k in KPTS:
        want = np.sort(np.concatenate([model.bands([k]).ravel()] * 2))
        assert np.allclose(np.sort(sp.bands([k]).ravel()), want)


@pytest.mark.parametrize("model", [square(tp=-0.3), honeycomb(), haldane_like()])
def test_to_spinful_is_block_diagonal_and_identical_per_spin(model):
    """Degenerate bands would also come from a spin-mixing but isospectral
    construction, so check the block structure itself: kron(I2, t)."""
    sp = model.to_spinful()
    n = model.layout.dim
    for R, t in model.hoppings.items():
        T = sp.hoppings[R]
        assert np.allclose(T[:n, :n], t)          # up-up
        assert np.allclose(T[n:, n:], t)          # dn-dn
        assert np.allclose(T[:n, n:], 0.0)        # no spin mixing
        assert np.allclose(T[n:, :n], 0.0)


def test_zeeman_z_splits_bands_and_puts_spin_up_first():
    """Pins the layout convention that spin-up leads: a positive bz must
    raise the *leading* block, not merely split the spectrum."""
    bz = 0.35
    base = square(t=1.0)
    m = base.to_spinful().add_zeeman([0.0, 0.0, bz])
    n = base.layout.dim
    for k in KPTS:
        eps = base.hk(k)
        h = m.hk(k)
        assert np.allclose(h[:n, :n], eps + bz * np.eye(n))
        assert np.allclose(h[n:, n:], eps - bz * np.eye(n))
        assert np.allclose(np.sort(m.bands([k]).ravel()),
                           np.sort(np.concatenate([base.bands([k]).ravel() + bz,
                                                   base.bands([k]).ravel() - bz])))


def test_zeeman_x_mixes_spin_without_shifting_the_diagonal():
    bx = 0.4
    base = square(t=1.0)
    m = base.to_spinful().add_zeeman([bx, 0.0, 0.0])
    n = base.layout.dim
    for k in KPTS:
        h = m.hk(k)
        assert np.allclose(h[:n, :n], base.hk(k))       # diagonal blocks untouched
        assert np.allclose(h[:n, n:], bx * np.eye(n))   # transverse field mixes spin
        # spectrum still splits by +/- |b|, since sigma_x has eigenvalues +/-1
        assert np.allclose(np.sort(m.bands([k]).ravel()),
                           np.sort(np.concatenate([base.bands([k]).ravel() + bx,
                                                   base.bands([k]).ravel() - bx])))


def test_zeeman_magnitude_is_direction_independent():
    """A field of fixed magnitude must split the same way whichever way it
    points -- which fails if any Pauli matrix is wrong."""
    base = chain(t=1.0).to_spinful()
    b = 0.3
    ref = np.sort(base.add_zeeman([0, 0, b]).bands(KPTS[:, :1]), axis=1)
    for direction in ([b, 0, 0], [0, b, 0], [0, 0, -b],
                      list(np.array([1, 1, 1]) * b / np.sqrt(3))):
        got = np.sort(base.add_zeeman(direction).bands(KPTS[:, :1]), axis=1)
        assert np.allclose(got, ref)


def test_pauli_algebra():
    """spin_matrix is used by both Zeeman and the triplet d-vector, so its
    conventions are load-bearing: sigma_i sigma_j = delta_ij + i eps_ijk sigma_k."""
    x, y, z = (spin_matrix(v) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1]))
    eye = np.eye(2)
    for s in (x, y, z):
        assert np.allclose(s @ s, eye)
        assert np.allclose(s, s.conj().T)
    assert np.allclose(x @ y, 1j * z)
    assert np.allclose(y @ z, 1j * x)
    assert np.allclose(z @ x, 1j * y)
    assert np.allclose(z, np.diag([1.0, -1.0]))   # up is the +1 eigenvalue


def test_spin_transform_error_cases():
    with pytest.raises(ValueError, match="already carries a spin index"):
        chain().to_spinful().to_spinful()
    with pytest.raises(ValueError, match="needs a spinful model"):
        chain().add_zeeman([0, 0, 0.1])
    with pytest.raises(ValueError, match="3-component"):
        chain().to_spinful().add_zeeman([0.1, 0.2])
