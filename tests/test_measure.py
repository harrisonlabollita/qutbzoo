"""Measurement tests.

Observables are checked against quantities known some other way: the
magnetization against the Zeeman field that produced it, occupation against
``density()``, and -- the one that matters most -- the same physical answer
read out through a *rotated* cluster basis, where the indices bear no relation
to sites at all.
"""

import numpy as np
import pytest

pytest.importorskip("triqs", reason="TRIQS not available")

from triqs.mesh import MeshImFreq                                   # noqa: E402

from qutbzoo import honeycomb, square, triangular                   # noqa: E402
from qutbzoo.cluster import cluster_block_structure                 # noqa: E402
from qutbzoo.measure import operator                                # noqa: E402

BETA = 20.0


def mesh(n_iw=1024):
    return MeshImFreq(beta=BETA, statistic="Fermion", n_iw=n_iw)


@pytest.mark.parametrize(
    "field, axis",
    [([0, 0, 0.4], 2), ([0.4, 0, 0], 0), ([0, 0.4, 0], 1),
     ([0, 0, -0.4], 2)],
)
def test_magnetization_opposes_the_field_that_produced_it(field, axis):
    """H = b.sigma raises the aligned state, so it is less occupied and
    <sigma> points anti-parallel to b. This pins the density-matrix index
    convention -- a transpose would flip sigma_y alone."""
    m = square(t=1.0).to_spinful().add_zeeman(field)
    bs = m.block_structure(merge=[[0, 1]])
    G = m.gloc(mesh(), mu=0.0, nk=12, block_structure=bs)
    mvec = m.magnetization(G, block_structure=bs)

    assert np.sign(mvec[axis]) == -np.sign(field[axis])
    for other in set(range(3)) - {axis}:
        assert abs(mvec[other]) < 1e-9
    assert abs(np.linalg.norm(mvec) - abs(mvec[axis])) < 1e-9


def test_magnetization_magnitude_is_direction_independent():
    base = square(t=1.0).to_spinful()
    ref = None
    for field in ([0, 0, 0.4], [0.4, 0, 0], [0, 0.4, 0],
                  list(np.array([1, 1, 1]) * 0.4 / np.sqrt(3))):
        m = base.add_zeeman(field)
        bs = m.block_structure(merge=[[0, 1]])
        G = m.gloc(mesh(), mu=0.0, nk=12, block_structure=bs)
        norm = np.linalg.norm(m.magnetization(G, block_structure=bs))
        if ref is None:
            ref = norm
        assert abs(norm - ref) < 1e-6


def test_occupation_agrees_with_the_total_density():
    m = honeycomb(t=1.0).to_spinful()
    bs = m.block_structure()
    for mu in (-0.5, 0.0, 0.6):
        G = m.gloc(mesh(), mu=mu, nk=10, block_structure=bs)
        assert abs(m.occupation(G, block_structure=bs)
                   - m.density(mesh(), mu=mu, nk=10, block_structure=bs)) < 1e-8


def test_occupation_splits_by_label_and_sums_back():
    """Selecting by sublattice must partition the total, not merely return
    something plausible."""
    m = honeycomb(t=1.0).to_spinful()
    bs = m.block_structure()
    G = m.gloc(mesh(), mu=0.3, nk=10, block_structure=bs)
    total = m.occupation(G, block_structure=bs)
    a = m.occupation(G, block_structure=bs, sublattice="A")
    b = m.occupation(G, block_structure=bs, sublattice="B")
    assert abs(a + b - total) < 1e-9
    assert abs(a - b) < 1e-6          # honeycomb sublattices are equivalent


def test_occupation_splits_by_spin_under_a_field():
    m = square(t=1.0).to_spinful().add_zeeman([0, 0, 0.4])
    bs = m.block_structure()
    G = m.gloc(mesh(), mu=0.0, nk=12, block_structure=bs)
    up = m.occupation(G, block_structure=bs, spin="up")
    dn = m.occupation(G, block_structure=bs, spin="dn")
    assert up < dn                                        # +bz raises spin-up
    mz = m.magnetization(G, block_structure=bs)[2]
    assert abs((up - dn) - mz) < 1e-9                     # <sigma_z> = n_up - n_dn


def test_reduced_nambu_occupation_carries_the_factor_of_two():
    base = square(t=1.0).to_spinful()
    red = base.reduced_nambu()
    for mu in (-0.4, 0.0, 0.5):
        Gr = red.gloc(mesh(), mu=mu, nk=10)
        Gb = base.gloc(mesh(), mu=mu, nk=10)
        assert abs(red.occupation(Gr) - base.occupation(Gb)) < 5e-3


def test_magnetization_refuses_the_reduced_spinor():
    """Spin is not an axis there, so a spin observable has no meaning -- say
    so rather than return the Nambu index dressed up as spin."""
    m = square(t=1.0).to_spinful().reduced_nambu()
    G = m.gloc(mesh(64), mu=0.0, nk=4)
    with pytest.raises(ValueError, match="spin observables need a spin axis"):
        m.magnetization(G)


def test_anomalous_vanishes_without_pairing_and_appears_with_it():
    base = square(t=1.0).to_spinful()
    msh = mesh(512)
    bare = base.reduced_nambu()
    assert np.abs(bare.anomalous(bare.gloc(msh, mu=0.0, nk=8))).max() < 1e-9

    paired = base.reduced_nambu(singlet={(0, 0, 0): 0.2})
    assert np.abs(paired.anomalous(paired.gloc(msh, mu=0.0, nk=8))).max() > 0.05


def test_anomalous_reproduces_the_dwave_sign_structure():
    """Read through a *rotated* cluster basis, whose indices bear no relation
    to sites -- density_matrix has to un-rotate for this to come out as a
    site-resolved quantity at all."""
    delta = 0.15
    base = square(t=1.0).supercell(2, 2).to_spinful()
    m = base.reduced_nambu(
        singlet=base.bond_pairing({(1, 0, 0): +delta, (0, 1, 0): -delta})
    )
    bs = cluster_block_structure(m, [[2, 0], [0, 2]])
    G = m.gloc(mesh(512), mu=0.0, nk=10, block_structure=bs)
    F = m.anomalous(G, block_structure=bs)          # back in the site basis

    assert np.allclose(np.diag(F), 0.0, atol=1e-9)  # pairing lives on bonds

    # The overall sign of <c c> relative to Delta is a convention of the Nambu
    # Green's function; what is physical -- and what makes it d-wave -- is that
    # x-bonds and y-bonds carry *opposite* signs with equal magnitude.
    pos = m.site_positions
    xs, ys = [], []
    for a in range(4):
        for b in range(4):
            sep = pos[b] - pos[a]
            if np.isclose(np.linalg.norm(sep), 1.0):
                (xs if abs(sep[0]) > 0.5 else ys).append(F[a, b].real)
    assert xs and ys
    assert np.ptp(xs) < 1e-9 and np.ptp(ys) < 1e-9      # each family is uniform
    assert np.sign(xs[0]) == -np.sign(ys[0]), (xs[0], ys[0])
    assert abs(abs(xs[0]) - abs(ys[0])) < 1e-9
    assert abs(xs[0]) > 0.01                            # and not merely zero


def test_measurement_agrees_across_blockings():
    """The same number through the plain blocking and the rotated cluster
    one: if density_matrix did not un-rotate, these would differ."""
    base = square(t=1.0).supercell(2, 2).to_spinful()
    m = base.reduced_nambu(
        singlet=base.bond_pairing({(1, 0, 0): 0.1, (0, 1, 0): -0.1})
    )
    msh = mesh(512)
    plain = m.block_structure()
    clust = cluster_block_structure(m, [[2, 0], [0, 2]])
    Gp = m.gloc(msh, mu=-0.3, nk=8, block_structure=plain)
    Gc = m.gloc(msh, mu=-0.3, nk=8, block_structure=clust)
    assert abs(m.occupation(Gp, block_structure=plain)
               - m.occupation(Gc, block_structure=clust)) < 1e-8
    assert np.allclose(m.anomalous(Gp, block_structure=plain),
                       m.anomalous(Gc, block_structure=clust), atol=1e-8)


def test_operator_matrices_have_the_expected_structure():
    layout = honeycomb(t=1.0).to_spinful().layout
    n_all = operator(layout, "n")
    assert np.allclose(n_all, np.eye(layout.dim))
    n_a = operator(layout, "n", sublattice="A")
    assert np.trace(n_a).real == 2                       # one site, two spins
    sz = operator(layout, "sz")
    assert np.allclose(np.diag(sz), [1, 1, -1, -1])      # spin-up leads
    with pytest.raises(KeyError, match="unknown observable"):
        operator(layout, "nonsense")


def test_expectation_of_the_identity_is_the_total_occupation():
    m = square(t=1.0).to_spinful()
    bs = m.block_structure()
    G = m.gloc(mesh(), mu=0.2, nk=10, block_structure=bs)
    ident = np.eye(m.layout.dim)
    assert abs(m.expectation(G, ident, block_structure=bs).real
               - m.occupation(G, block_structure=bs)) < 1e-9
