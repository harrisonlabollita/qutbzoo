"""Each lattice is checked against its closed-form dispersion.

These pin the Bloch convention (H(k) = sum_R t(R) e^{2 pi i k.R}) and the
sign convention (t is the amplitude in H = -t sum c^dag c) by test rather
than by comment, since every later transform inherits both.
"""

import numpy as np
import pytest

from qutbzoo import chain, honeycomb, square, triangular

RNG = np.random.default_rng(20260816)
KPTS = RNG.uniform(-0.5, 0.5, size=(24, 3))


def test_chain_dispersion():
    t = 0.7
    m = chain(t=t)
    k = KPTS[:, :1]
    expected = -2 * t * np.cos(2 * np.pi * k[:, 0])
    assert np.allclose(m.bands(k).ravel(), expected)


@pytest.mark.parametrize("tp", [0.0, -0.3])
def test_square_dispersion(tp):
    t = 1.0
    m = square(t=t, tp=tp)
    kx, ky = 2 * np.pi * KPTS[:, 0], 2 * np.pi * KPTS[:, 1]
    expected = -2 * t * (np.cos(kx) + np.cos(ky)) - 4 * tp * np.cos(kx) * np.cos(ky)
    assert np.allclose(m.bands(KPTS[:, :2]).ravel(), expected)


def test_triangular_dispersion():
    t = 1.3
    m = triangular(t=t)
    k1, k2 = KPTS[:, 0], KPTS[:, 1]
    expected = -2 * t * (
        np.cos(2 * np.pi * k1)
        + np.cos(2 * np.pi * k2)
        + np.cos(2 * np.pi * (k1 - k2))
    )
    assert np.allclose(m.bands(KPTS[:, :2]).ravel(), expected)


def test_honeycomb_dispersion():
    t = 0.9
    m = honeycomb(t=t)
    k1, k2 = KPTS[:, 0], KPTS[:, 1]
    f = -t * (1 + np.exp(-2j * np.pi * k2) + np.exp(-2j * np.pi * k1))
    expected = np.sort(np.stack([-np.abs(f), np.abs(f)], axis=1), axis=1)
    assert np.allclose(m.bands(KPTS[:, :2]), expected)


def test_honeycomb_gap_at_gamma_and_dirac_point_at_K():
    t = 1.0
    m = honeycomb(t=t)
    assert np.allclose(m.bands([[0.0, 0.0, 0.0]]).ravel(), [-3 * t, 3 * t])
    for K in ([1 / 3, -1 / 3, 0.0], [-1 / 3, 1 / 3, 0.0]):
        assert np.allclose(m.bands([K]).ravel(), [0.0, 0.0], atol=1e-12)


def test_honeycomb_offdiagonal_pins_the_bloch_phase_sign():
    """Eigenvalues cannot detect a flipped Bloch phase: every lattice here
    has inversion symmetry, so H(k) and H(-k) are isospectral and all the
    dispersion tests above pass under exp(-2 pi i k.R) too. Comparing the
    complex off-diagonal element itself is what actually pins the sign --
    and the vanishing diagonal confirms A-B bonds were not written as A-A.
    """
    t = 0.9
    m = honeycomb(t=t)
    for k in KPTS:
        f = -t * (
            1 + np.exp(-2j * np.pi * k[1]) + np.exp(-2j * np.pi * k[0])
        )
        h = m.hk(k)
        assert np.allclose(h[0, 1], f, atol=1e-13)
        assert np.allclose(h[1, 0], np.conj(f), atol=1e-13)
        assert np.allclose(np.diag(h), 0.0, atol=1e-13)


@pytest.mark.parametrize(
    "model", [chain(), square(tp=-0.3), triangular(), honeycomb()]
)
def test_hk_is_periodic_in_reciprocal_lattice_vectors(model):
    """H(k + G) = H(k) for integer G, which fails if the 2 pi is dropped
    from the phase."""
    for k in KPTS:
        for G in ([1, 0, 0], [0, -1, 0], [2, 1, 0]):
            assert np.allclose(model.hk(k), model.hk(k + np.array(G)), atol=1e-12)


@pytest.mark.parametrize(
    "model", [chain(), square(tp=-0.3), triangular(), honeycomb()]
)
def test_hk_many_agrees_with_hk(model):
    batched = model.hk_many(KPTS)
    for i, k in enumerate(KPTS):
        assert np.allclose(batched[i], model.hk(k))


def test_non_hermitian_hoppings_are_rejected():
    """A dangling t(R) with no t(-R) partner gives a silently non-Hermitian
    H(k) that every downstream consumer would accept."""
    m = chain()
    bad = {k: v.copy() for k, v in m.hoppings.items()}
    bad[(2, 0, 0)] = np.array([[0.5]], dtype=complex)  # no (-2,0,0) partner
    with pytest.raises(ValueError, match="no counterpart"):
        m._replace(hoppings=bad)


def test_displacement_along_non_periodic_direction_is_rejected():
    m = square()
    bad = {k: v.copy() for k, v in m.hoppings.items()}
    bad[(0, 0, 1)] = np.array([[0.5]], dtype=complex)
    bad[(0, 0, -1)] = np.array([[0.5]], dtype=complex)
    with pytest.raises(ValueError, match="non-periodic direction"):
        m._replace(hoppings=bad)


def test_add_onsite_shifts_every_band_rigidly():
    m = chain(t=1.0)
    shifted = m.add_onsite([[0.4]])
    assert np.allclose(
        shifted.bands(KPTS[:, :1]).ravel(), m.bands(KPTS[:, :1]).ravel() + 0.4
    )


def test_add_onsite_rejects_a_non_hermitian_term():
    """An R=0 term is its own conjugate partner, so it cannot be symmetrised
    on the caller's behalf -- it has to be rejected."""
    with pytest.raises(ValueError, match="must be Hermitian"):
        chain().add_onsite([[0.4j]])


def test_add_hopping_supplies_the_conjugate_partner():
    """Callers give one direction; the -R partner must appear on its own,
    or the model would fail its own Hermiticity check."""
    m = chain(t=1.0).add_hopping((2, 0, 0), [[0.25]])
    assert np.allclose(m.hoppings[(-2, 0, 0)], np.array([[0.25]]))
    k = KPTS[:, :1]
    expected = -2 * np.cos(2 * np.pi * k[:, 0]) + 2 * 0.25 * np.cos(
        4 * np.pi * k[:, 0]
    )
    assert np.allclose(m.bands(k).ravel(), expected)


@pytest.mark.parametrize("tp", [0.0, 0.4, 1.0])
def test_anisotropic_triangular_dispersion(tp):
    """tp interpolates between the square net (tp=0) and the isotropic
    triangular lattice (tp=t); the third bond direction must carry tp alone."""
    t = 1.0
    m = triangular(t=t, tp=tp)
    k1, k2 = KPTS[:, 0], KPTS[:, 1]
    expected = -2 * t * (np.cos(2 * np.pi * k1) + np.cos(2 * np.pi * k2)) \
        - 2 * tp * np.cos(2 * np.pi * (k1 - k2))
    assert np.allclose(m.bands(KPTS[:, :2]).ravel(), expected)


def test_triangular_defaults_to_isotropic():
    ks = KPTS[:, :2]
    assert np.allclose(triangular(t=1.3).bands(ks), triangular(t=1.3, tp=1.3).bands(ks))
