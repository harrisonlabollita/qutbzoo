"""Spiral tests.

The decisive one is :func:`test_spiral_matches_the_explicit_supercell`: the
rotated-frame single-cell model and the lab-frame supercell with explicit
site-by-site moments are two genuinely different constructions of the same
physics, so agreeing spectra check the whole formalism -- phase sign, the
intra-cell part of the bond displacement, the fractional-coordinate
conversion and the rotated-frame field direction -- at once.
"""

import numpy as np
import pytest

from _models import folding_partners
from qutbzoo import chain, honeycomb, square, triangular
from qutbzoo.supercell import normalize_supercell_matrix

RNG = np.random.default_rng(1120)
KPTS = RNG.uniform(-0.5, 0.5, size=(10, 3))


@pytest.mark.parametrize("model", [chain(), square(tp=-0.3), honeycomb(), triangular()])
def test_zero_q_is_the_identity(model):
    sp = model.to_spinful()
    rotated = sp.spiral([0.0, 0.0, 0.0])
    for R, T in sp.hoppings.items():
        assert np.allclose(rotated.hoppings[R], T)


@pytest.mark.parametrize("model", [chain(t=1.0), square(t=1.0, tp=-0.3), triangular(t=1.3)])
@pytest.mark.parametrize("q", [[0.25, 0.0, 0.0], [1 / 3, 1 / 3, 0.0], [0.137, -0.42, 0.0]])
def test_one_site_spiral_is_a_spin_dependent_momentum_shift(model, q):
    """For a one-site cell the rotation is exactly eps_up(k) = eps(k - q/2)
    and eps_dn(k) = eps(k + q/2). Checking the two spin blocks separately
    (rather than the spectrum) pins the sign, which a sorted spectrum could
    not: swapping the two spins leaves the eigenvalues untouched.
    """
    q = np.asarray(q)
    sp = model.to_spinful().spiral(q)
    for k in KPTS:
        h = sp.hk(k)
        assert np.allclose(h[0, 0], model.hk(k - q / 2)[0, 0], atol=1e-12)
        assert np.allclose(h[1, 1], model.hk(k + q / 2)[0, 0], atol=1e-12)


@pytest.mark.parametrize(
    "lattice, q, M",
    [
        # the genuine 120-degree state: q = K = (1/3,-1/3) with the det-3
        # cell it is commensurate with
        (triangular(t=1.0), [1 / 3, -1 / 3, 0.0], [[2, -1], [1, 1]]),
        # a different commensurate 3-cell spiral (q is a generic point, not K)
        (triangular(t=1.0), [1 / 3, 1 / 3, 0.0], [[2, 1], [-1, 1]]),
        (triangular(t=1.0), [1 / 3, 1 / 3, 0.0], [[1, -1], [1, 2]]),
        (square(t=1.0), [0.5, 0.0, 0.0], [[2, 0], [0, 1]]),            # stripe
        (square(t=1.0), [0.5, 0.5, 0.0], [[2, 0], [0, 2]]),            # Neel
        (honeycomb(t=1.0), [0.5, 0.0, 0.0], [[2, 0], [0, 1]]),         # two sites/cell
    ],
)
def test_spiral_matches_the_explicit_supercell(lattice, q, M):
    """Rotated-frame single cell vs lab-frame supercell with explicit moments.

    The honeycomb case matters most: with two sites per cell the bond phase
    has an intra-cell part that is *not* absorbable into a momentum shift
    once a transverse field is present, so it exercises the position
    bookkeeping that the one-site lattices cannot.

    Known blind spot: this compares spectra *summed over a folding set*,
    which is invariant under a per-k relabelling even when individual k
    spectra differ. ``test_bond_phase_matches_a_cartesian_derivation``
    covers that per-bond and per-k.
    """
    h, q = 0.4, np.asarray(q, dtype=float)
    Mfull = normalize_supercell_matrix((M,), lattice.dimension)
    assert np.allclose(Mfull @ q, np.rint(Mfull @ q)), "q must be commensurate with M"

    # rotated frame: one cell, uniform transverse field (flat spiral, theta=pi/2)
    rotated = lattice.to_spinful().spiral(q).add_zeeman([h, 0.0, 0.0])

    # lab frame: supercell carrying the actual site-by-site moment directions
    Ainv = np.linalg.inv(lattice.units)

    def moment(r):
        phi = 2 * np.pi * float(np.dot(q, r @ Ainv))
        return [h * np.cos(phi), h * np.sin(phi), 0.0]

    lab = lattice.supercell(M).to_spinful().add_zeeman(moment)

    n_cells = abs(int(round(np.linalg.det(Mfull))))
    assert lab.layout.dim == n_cells * rotated.layout.dim

    for _ in range(5):
        K = RNG.uniform(-0.5, 0.5, size=3)
        K[lattice.dimension:] = 0.0
        # The rotation multiplies spin-up by exp(-i (q/2).R) and spin-down by
        # its conjugate, so it displaces the rotated-frame zone by q/2
        # relative to the lab one: the rotated momenta folding onto the lab
        # supercell momentum K are inv(M)(K + g) + q/2, not inv(M)(K + g).
        partners = [k + q / 2 for k in folding_partners(Mfull, K)]
        assert len(partners) == n_cells
        want = np.sort(
            np.concatenate([rotated.bands([k]).ravel() for k in partners])
        )
        assert np.allclose(np.sort(lab.bands([K]).ravel()), want, atol=1e-9)


@pytest.mark.parametrize("lattice", [chain(t=1.0), square(t=1.0), honeycomb(t=0.9),
                                     triangular(t=1.0)])
@pytest.mark.parametrize("q", [[0.5, 0.0, 0.0], [1 / 3, 1 / 3, 0.0], [0.21, -0.37, 0.0]])
def test_bond_phase_matches_a_cartesian_derivation(lattice, q):
    """Per-bond check of exp(-i q_cart . d / 2), with d the *cartesian* bond
    vector r_b - r_a + R.A.

    Derived through cartesian coordinates and an explicit reciprocal basis,
    where the implementation works in fractional coordinates -- so this also
    validates the coordinate conversion rather than restating it.

    It is per-bond and per-k on purpose. ``test_spiral_matches_the_explicit_
    supercell`` compares spectra summed over a folding set, which stays
    invariant under a per-k relabelling; reversing the intra-cell bond
    direction is exactly such an error, and slips past it.
    """
    q = np.asarray(q, dtype=float)
    A = lattice.units
    q_cart = 2 * np.pi * np.linalg.inv(A) @ q      # q_cart . a_i = 2 pi q_i
    base = lattice.to_spinful()
    rot = base.spiral(q)
    n_so = lattice.layout.n_site_orbitals
    pos = lattice.site_positions

    for R, T in base.hoppings.items():
        new = rot.hoppings[R]
        for a in range(n_so):
            for b in range(n_so):
                d = pos[b] + np.asarray(R, dtype=float) @ A - pos[a]
                phase = np.exp(-0.5j * np.dot(q_cart, d))
                assert np.allclose(new[a, b], T[a, b] * phase, atol=1e-12)
                assert np.allclose(
                    new[n_so + a, n_so + b],
                    T[n_so + a, n_so + b] * phase.conj(),
                    atol=1e-12,
                )


def test_incommensurate_q_stays_one_cell():
    """The reason the formalism exists: no supercell can represent this q,
    and the ordering wavevector can be scanned continuously."""
    m = triangular(t=1.0)
    energies = []
    for qx in np.linspace(0.0, 0.5, 11):
        rot = m.to_spinful().spiral([qx, 0.0, 0.0]).add_zeeman([0.4, 0.0, 0.0])
        assert rot.layout.n_sites == 1
        energies.append(rot.bands([[0.1, 0.2, 0.0]]).ravel())
    energies = np.array(energies)
    assert np.ptp(energies) > 1e-6                # q genuinely changes the bands
    assert np.all(np.isfinite(energies))


def test_spiral_then_nambu_conjugates_the_hole_phases():
    """Nambu conjugates the particle block, which is exactly the phase the
    hole sector of a spiral needs -- so the composition is correct without
    any spiral-specific code in nambu()."""
    q = [0.3, 0.1, 0.0]
    rot = square(t=1.0).to_spinful().spiral(q)
    nb = rot.nambu()
    N = rot.layout.dim
    for R, T in rot.hoppings.items():
        assert np.allclose(nb.hoppings[R][:N, :N], T)
        assert np.allclose(nb.hoppings[R][N:, N:], -T.conj())


def test_spin_mixing_before_spiral_is_rejected():
    """A transverse field before the rotation would transform with
    phi_i + phi_j, which is not translation invariant -- so it cannot be
    silently accepted."""
    mixed = square(t=1.0).to_spinful().add_zeeman([0.3, 0.0, 0.0])
    with pytest.raises(ValueError, match="spin-diagonal"):
        mixed.spiral([0.25, 0.0, 0.0])

    # a longitudinal field commutes with the rotation and is fine
    longitudinal = square(t=1.0).to_spinful().add_zeeman([0.0, 0.0, 0.3])
    longitudinal.spiral([0.25, 0.0, 0.0])


def test_spiral_error_cases():
    with pytest.raises(ValueError, match="needs a spinful model"):
        square().spiral([0.25, 0.0, 0.0])
    with pytest.raises(NotImplementedError, match="before Nambu doubling"):
        square().to_spinful().nambu().spiral([0.25, 0.0, 0.0])
